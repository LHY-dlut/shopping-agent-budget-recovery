#!/usr/bin/env python3
"""Audit frozen training splits and the blind Final task list without model dependencies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def task_ids(path: Path) -> list[int]:
    values = [int(row["task_id"]) for row in rows(path)]
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate task_id: {path}")
    return values


def audit(root: Path, grpo_train_override: Path | None = None) -> dict:
    manifest = json.loads((root / "data/sft_curriculum/manifest.json").read_text(encoding="utf-8"))
    evaluation = json.loads((root / "data/evaluation/metadata.json").read_text(encoding="utf-8"))
    grpo = json.loads((root / "data/grpo/metadata.json").read_text(encoding="utf-8"))
    checks = []

    def check(name: str, actual, expected) -> None:
        if isinstance(actual, set):
            actual, expected = actual == expected, True
        checks.append({"name": name, "ok": actual == expected, "actual": actual, "expected": expected})

    for name, entry in (("sft_source", manifest["source"]), ("sft_labels", manifest["labels"]),
                        ("final_tasks", manifest["evaluation"])):
        check(name + "_sha256", sha256(root / entry["path"]), entry["sha256"])
    final_path = root / "data/evaluation/tasks.jsonl"
    check("final_metadata_sha256", sha256(final_path), evaluation["sha256"])
    final_ids = set(task_ids(final_path))
    check("final_count", len(final_ids), evaluation["tasks"])

    source = rows(root / manifest["source"]["path"])
    source_ids = [int(row["task_id"]) for row in source]
    check("sft_rows", len(source), manifest["counts"]["rows"])
    check("sft_unique_task_ids", len(source_ids), len(set(source_ids)))
    check("sft_final_overlap", len(set(source_ids) & final_ids), 0)
    bucket_train, bucket_val = set(), set()
    for name, bucket in manifest["buckets"].items():
        train = set(bucket["train_task_ids"])
        val = set(bucket["validation_task_ids"])
        check(name + "_rows", len(train | val), bucket["rows"])
        check(name + "_split_overlap", len(train & val), 0)
        bucket_train.update(train)
        bucket_val.update(val)
    check("sft_train_count", len(bucket_train), manifest["counts"]["train"])
    check("sft_validation_count", len(bucket_val), manifest["counts"]["validation"])
    check("sft_split_overlap", len(bucket_train & bucket_val), 0)
    check("sft_manifest_matches_source", bucket_train | bucket_val, set(source_ids))
    for name, stage in manifest["stages"].items():
        ids = set().union(*(set(manifest["buckets"][b]["train_task_ids"]) for b in stage["buckets"]))
        check("stage_" + name + "_train_rows", len(ids), stage["train_rows"])
    review = set(manifest["review_flags"]["candidate_comparison_under_evidenced"])

    for split in ("train", "validation"):
        info = grpo[split]
        check("grpo_" + split + "_parquet_sha256", sha256(root / info["parquet"]), info["parquet_sha256"])
        ids = set(task_ids(root / info["jsonl"]))
        check("grpo_" + split + "_count", len(ids), info["tasks"])
        check("grpo_" + split + "_final_overlap", len(ids & final_ids), 0)
    if grpo_train_override is None:
        grpo_train = set(task_ids(root / grpo["train"]["jsonl"]))
    else:
        import pyarrow.parquet as pq
        derived_manifest = json.loads((grpo_train_override.parent / "manifest.json").read_text(encoding="utf-8"))
        check("derived_grpo_hash", sha256(grpo_train_override), derived_manifest["output_sha256"])
        check("derived_grpo_parent_hash", derived_manifest["source_sha256"], grpo["train"]["parquet_sha256"])
        grpo_train = {int(row["task_id"]) for row in pq.read_table(grpo_train_override, columns=["extra_info"])["extra_info"].to_pylist()}
        check("derived_grpo_count", len(grpo_train), derived_manifest["rows"])
        check("derived_grpo_final_overlap", len(grpo_train & final_ids), 0)
    grpo_val = set(task_ids(root / grpo["validation"]["jsonl"]))
    check("grpo_split_overlap", len(grpo_train & grpo_val), 0)
    # Reusing SFT train tasks in online RL is a protocol choice. Reusing SFT
    # development tasks for GRPO training contaminates checkpoint selection.
    check("grpo_train_sft_validation_overlap", len(grpo_train & bucket_val), 0)

    malformed = []
    for row in source:
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or not any(m.get("role") == "assistant" for m in messages):
            malformed.append(row.get("task_id"))
    check("sft_malformed_rows", len(malformed), 0)
    return {"status": "PASSED_CPU" if all(c["ok"] for c in checks) else "FAILED",
            "upstream_commit": "449bba2686a6ff07327cb3ea77e5f0f91ebb4239",
            "checks": checks, "malformed_task_ids": malformed,
            "observations": {
                "review_flagged_in_sft_train": len(review & bucket_train),
                "grpo_train_sft_train_overlap_ids": sorted(grpo_train & bucket_train),
                "grpo_train_sft_validation_overlap_ids": sorted(grpo_train & bucket_val),
            }}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grpo-train", type=Path, help="derived GRPO train parquet to validate")
    args = parser.parse_args()
    result = audit(args.root, args.grpo_train)
    output = json.dumps(result, ensure_ascii=False, indent=2, default=lambda x: sorted(x) if isinstance(x, set) else str(x))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    if result["status"] != "PASSED_CPU":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

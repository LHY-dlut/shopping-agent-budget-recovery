#!/usr/bin/env python3
"""Derive a GRPO train parquet excluding SFT development task IDs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        manifest_path = output / "manifest.json"
        target_path = output / "train.parquet"
        if manifest_path.is_file() and target_path.is_file():
            prior = json.loads(manifest_path.read_text(encoding="utf-8"))
            source = ROOT / "data/grpo/train.parquet"
            current_source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            current_sft_hash = hashlib.sha256((ROOT / "data/sft_curriculum/manifest.json").read_bytes()).hexdigest()
            if (prior.get("source_sha256") == current_source_hash
                    and prior.get("sft_manifest_sha256") == current_sft_hash
                    and prior.get("output_sha256") == hashlib.sha256(target_path.read_bytes()).hexdigest()
                    and prior.get("excluded_sft_development_task_ids") == [7682, 14953]
                    and prior.get("rows") == 998):
                print(json.dumps({**prior, "idempotent_reuse": True}, ensure_ascii=False, indent=2))
                return
        raise SystemExit(f"refusing to overwrite unverified derived output: {output}")

    import pyarrow as pa
    import pyarrow.parquet as pq

    source = ROOT / "data/grpo/train.parquet"
    metadata = json.loads((ROOT / "data/grpo/metadata.json").read_text(encoding="utf-8"))
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_hash != metadata["train"]["parquet_sha256"]:
        raise SystemExit("source GRPO parquet hash mismatch")
    manifest = json.loads((ROOT / "data/sft_curriculum/manifest.json").read_text(encoding="utf-8"))
    sft_dev = set().union(*(set(bucket["validation_task_ids"]) for bucket in manifest["buckets"].values()))
    table = pq.read_table(source)
    ids = [int(row["task_id"]) for row in table["extra_info"].to_pylist()]
    if len(ids) != len(set(ids)) or len(ids) != metadata["train"]["tasks"]:
        raise SystemExit("unexpected GRPO task IDs or row count")
    jsonl_ids = {json.loads(line)["task_id"] for line in (ROOT / metadata["train"]["jsonl"]).read_text(encoding="utf-8").splitlines()}
    if set(ids) != jsonl_ids:
        raise SystemExit("GRPO parquet and JSONL task IDs differ")
    excluded = sorted(set(ids) & sft_dev)
    filtered = table.filter(pa.array([task_id not in sft_dev for task_id in ids]))
    if filtered.num_rows != len(ids) - len(excluded):
        raise SystemExit("filtered row count mismatch")
    output.mkdir(parents=True, exist_ok=True)
    target = output / "train.parquet"
    pq.write_table(filtered, target)
    record = {
        "source": str(source), "source_sha256": source_hash,
        "sft_manifest_sha256": hashlib.sha256((ROOT / "data/sft_curriculum/manifest.json").read_bytes()).hexdigest(),
        "excluded_sft_development_task_ids": excluded,
        "rows": filtered.num_rows, "output": str(target),
        "output_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "status": "DERIVED_DATA_ONLY; NO_TRAINING",
    }
    (output / "manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

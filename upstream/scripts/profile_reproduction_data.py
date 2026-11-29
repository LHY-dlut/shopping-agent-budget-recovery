#!/usr/bin/env python3
"""Profile train/dev data and freeze a teacher-free common development manifest."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def index_rows(rows: list[dict], name: str) -> dict[int, dict]:
    result = {}
    for row in rows:
        task_id = row["task_id"]
        if isinstance(task_id, bool) or not isinstance(task_id, int):
            raise ValueError(f"{name}: task_id must be an integer")
        if task_id in result:
            raise ValueError(f"{name}: duplicate task_id {task_id}")
        result[task_id] = row
    return result


def distribution(values) -> dict:
    values = sorted(values)
    if not values:
        return {"count": 0, "mean": None, "min": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    def percentile(q):
        position = (len(values) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        return values[lower] + (values[upper] - values[lower]) * (position - lower)
    return {"count": len(values), "mean": statistics.mean(values), "min": values[0],
            "p50": percentile(.5), "p90": percentile(.9), "p95": percentile(.95), "p99": percentile(.99), "max": values[-1]}


def token_profile(root, tokenizer, chat_template, *, max_length=24576):
    """Same renderer/mask as training; report full lengths before whole-row rejection."""
    from shopping_grpo.training.sft.dataset import inspect_supervised_example

    manifest_path = root / "data/sft_curriculum/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_path = root / manifest["source"]["path"]
    if digest(source_path) != manifest["source"]["sha256"]:
        raise ValueError("SFT source hash mismatch")
    source = index_rows(read_rows(source_path), "SFT")
    groups = {split: set().union(*(set(b[f"{key}_task_ids"]) for b in manifest["buckets"].values()))
              for split, key in (("train", "train"), ("dev", "validation"))}
    if groups["train"] & groups["dev"] or groups["train"] | groups["dev"] != set(source):
        raise ValueError("tokenizer profile split/source mismatch")
    # Read Final IDs only for exclusion; never render or tokenize Final content.
    final_ids = set(index_rows(read_rows(root / "data/evaluation/tasks.jsonl"), "Final"))
    if set(source) & final_ids:
        raise ValueError("SFT/Final contamination")
    for stage, spec in manifest.get("stages", {}).items():
        for split, key in (("train", "train"), ("dev", "validation")):
            groups[f"stage_{stage}_{split}"] = set().union(
                *(set(manifest["buckets"][b][f"{key}_task_ids"]) for b in spec["buckets"]))
    rows = []
    for task_id, row in sorted(source.items()):
        try:
            supervision = {}
            if "supervised_message_indices" in row:
                supervision["supervised_message_indices"] = row["supervised_message_indices"]
            inspected = inspect_supervised_example(row["messages"], row.get("tools") or [],
                                                   tokenizer, max_length, chat_template, **supervision)
        except (KeyError, TypeError, ValueError) as exc:
            inspected = {"total_tokens": None, "supervised_tokens": None,
                         "status": "REJECTED", "reason": "invalid_record", "error": str(exc)}
        rows.append({"task_id": task_id, **{k: v for k, v in inspected.items() if k != "example"}})

    summaries = {}
    for name, ids in groups.items():
        selected = [row for row in rows if row["task_id"] in ids]
        lengths = [row["total_tokens"] for row in selected if row["total_tokens"] is not None]
        unknown = len(selected) - len(lengths)
        over = sum(n > 24576 for n in lengths)
        summaries[name] = {"records": len(selected), "full_tokens": distribution(lengths),
                           "unmeasured_records": unknown,
                           "above_24576": {"count": over, "denominator": len(selected),
                                           "fraction": over / len(selected) if selected and not unknown else None,
                                           "exact": unknown == 0},
                           "kept": sum(r["status"] == "KEPT" for r in selected),
                           "rejections": dict(Counter(r["reason"] for r in selected if r["reason"])),
                           "fitting_train_task_ids": sorted(r["task_id"] for r in selected
                                if r["status"] == "KEPT" and r["task_id"] in groups["train"])}
    return {"measurement": "actual tokenizer + shared SFT processor template; full untruncated trajectories",
            "percentile_method": "linear interpolation at (n-1)*q", "max_length": max_length,
            "chat_template_kwargs": {"enable_thinking": False, "add_generation_prompt": False},
            "source_sha256": digest(source_path), "curriculum_sha256": digest(manifest_path),
            "mask_scope": "shared-builder structural checks; semantic token-span audit remains separate",
            "gpu_acceptance": "NOT_RUN", "groups": summaries}, rows


def trajectory_features(row: dict) -> dict:
    messages = row["messages"]
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    chars = Counter()
    signatures = []
    tools = Counter()
    observations = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("message content must be text for this dataset profiler")
        chars[role] += len(content)
        if role == "tool":
            observations.append(content)
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call["function"]
                arguments = function.get("arguments") or "{}"
                parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
                if not isinstance(parsed, dict):
                    raise ValueError("tool arguments must be an object")
                signature = (function["name"], json.dumps(parsed, ensure_ascii=False, sort_keys=True))
                signatures.append(signature)
                tools[function["name"]] += 1
                chars[role] += len(function["name"]) + len(arguments if isinstance(arguments, str) else signature[1])
    total = sum(chars.values())
    return {"task_id": row["task_id"], "messages": len(messages), "characters": total,
            "tool_characters": chars["tool"], "tool_character_share": chars["tool"] / total if total else 0,
            "action_attempts": len(signatures), "tool_counts": dict(tools),
            "consecutive_equal_action_signatures": sum(a == b for a, b in zip(signatures, signatures[1:])),
            "reused_action_signatures": len(signatures) - len(set(signatures)),
            "terminal_evidence_coverage_available": any('"evidence_coverage"' in text for text in observations),
            "structured_observations": sum("[SHOPPING_OBSERVATION_V2]" in text for text in observations)}


def summarize(features: list[dict], labels: dict[int, dict]) -> dict:
    tools = Counter()
    for row in features:
        tools.update(row["tool_counts"])
    total_chars = sum(row["characters"] for row in features)
    annotation_fields = ("difficulty", "trajectory_complexity", "domain", "price_band",
                         "needs_query_rewrite", "needs_candidate_comparison", "variant_complexity", "budget_risk", "loop_risk")
    annotations = {field: dict(sorted(Counter(str(labels[row["task_id"]].get(field, "missing"))
                      for row in features).items())) for field in annotation_fields}
    return {"rows": len(features),
            "distributions": {field: distribution(row[field] for row in features)
                for field in ("messages", "characters", "action_attempts", "tool_character_share")},
            "tool_character_share_pooled": sum(row["tool_characters"] for row in features) / total_chars if total_chars else None,
            "tool_counts": dict(sorted(tools.items())),
            "consecutive_equal_signature_task_ids": [row["task_id"] for row in features if row["consecutive_equal_action_signatures"]],
            "action_attempts_above_20": sum(row["action_attempts"] > 20 for row in features),
            "evidence_coverage_text_present_rows": sum(row["terminal_evidence_coverage_available"] for row in features),
            "teacher_annotations": annotations}


def build_profile(root: Path, grpo_train: Path) -> tuple[dict, list[dict], list[dict], dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    curriculum_path = root / "data/sft_curriculum/manifest.json"
    curriculum = json.loads(curriculum_path.read_text(encoding="utf-8"))
    source_path, labels_path = (root / curriculum[k]["path"] for k in ("source", "labels"))
    for key, path in (("source", source_path), ("labels", labels_path)):
        if digest(path) != curriculum[key]["sha256"]:
            raise ValueError(f"{key} hash mismatch")
    source = index_rows(read_rows(source_path), "SFT")
    labels = index_rows(read_rows(labels_path), "labels")
    sft_train = set().union(*(set(bucket["train_task_ids"]) for bucket in curriculum["buckets"].values()))
    sft_dev = set().union(*(set(bucket["validation_task_ids"]) for bucket in curriculum["buckets"].values()))
    if sft_train & sft_dev or sft_train | sft_dev != set(source) or set(labels) != set(source):
        raise ValueError("SFT split/source/label IDs mismatch")
    metadata_path = root / "data/grpo/metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    original = pq.read_table(root / metadata["train"]["parquet"])
    clean = pq.read_table(grpo_train)
    original_ids = [int(item["task_id"]) for item in original["extra_info"].to_pylist()]
    if len(original_ids) != len(set(original_ids)):
        raise ValueError("duplicate original GRPO task IDs")
    if digest(root / metadata["train"]["parquet"]) != metadata["train"]["parquet_sha256"]:
        raise ValueError("original GRPO hash mismatch")
    expected_clean = original.filter(pa.array([task_id not in sft_dev for task_id in original_ids]))
    if not clean.equals(expected_clean):
        raise ValueError("derived GRPO is not exactly original minus SFT dev")
    clean_manifest_path = grpo_train.parent / "manifest.json"
    clean_manifest = json.loads(clean_manifest_path.read_text(encoding="utf-8"))
    if clean_manifest["output_sha256"] != digest(grpo_train) or clean_manifest["source_sha256"] != digest(root / metadata["train"]["parquet"]) or clean_manifest["sft_manifest_sha256"] != digest(curriculum_path):
        raise ValueError("derived GRPO lineage mismatch")
    grpo_train_ids = {int(item["task_id"]) for item in clean["extra_info"].to_pylist()}
    grpo_val_path = root / metadata["validation"]["jsonl"]
    grpo_val = set(index_rows(read_rows(grpo_val_path), "GRPO validation"))
    val_parquet = root / metadata["validation"]["parquet"]
    if digest(val_parquet) != metadata["validation"]["parquet_sha256"]:
        raise ValueError("GRPO validation hash mismatch")
    val_ids = {int(item["task_id"]) for item in pq.read_table(val_parquet, columns=["extra_info"])["extra_info"].to_pylist()}
    if grpo_val != val_ids:
        raise ValueError("GRPO validation JSONL/parquet IDs differ")
    # Final contents are used ONLY for ID isolation and frozen-hash integrity.
    final_path = root / "data/evaluation/tasks.jsonl"
    final_meta = json.loads((root / "data/evaluation/metadata.json").read_text(encoding="utf-8"))
    final_ids = set(index_rows(read_rows(final_path), "Final"))
    if digest(final_path) != final_meta["sha256"] or len(final_ids) != final_meta["tasks"]:
        raise ValueError("Final manifest integrity mismatch")
    split_ids = {"sft_train": sft_train, "sft_dev": sft_dev, "grpo_train": grpo_train_ids, "grpo_validation": grpo_val}
    overlaps = {f"{a}__{b}": sorted(split_ids[a] & split_ids[b]) for a, b in combinations(split_ids, 2)}
    forbidden = {key: ids for key, ids in overlaps.items() if ids and key != "sft_train__grpo_train"}
    if forbidden or any(ids & final_ids for ids in split_ids.values()):
        raise ValueError(f"development/training/Final contamination: {forbidden}")
    features = [trajectory_features(source[task_id]) for task_id in sorted(source)]
    tasks = [{"task_id": task_id} for task_id in sorted(sft_dev)]
    paths = (curriculum_path, source_path, labels_path, metadata_path, grpo_train, clean_manifest_path, grpo_val_path, val_parquet, final_path)
    hashes = {path.resolve().relative_to(root.resolve()).as_posix(): digest(path) for path in paths}
    sft_meta = json.loads((root / "data/sft_pure_v4/metadata.json").read_text(encoding="utf-8"))
    annotations = {str(task_id): {key: labels[task_id].get(key) for key in ("difficulty", "needs_query_rewrite", "needs_candidate_comparison", "variant_complexity")} for task_id in sorted(sft_dev)}
    development = {"schema_version": "shopping-common-development-v1", "purpose": "model/prompt/checkpoint selection only; not Final",
                   "tasks": len(tasks), "task_ids": sorted(sft_dev), "sources_sha256": hashes,
                   "excluded_training_overlap": [], "grpo_validation_role": "separate 50-task training monitoring; not merged",
                   "teacher_annotations_for_analysis_only": annotations,
                   "actor_inputs": "task_id only; reset obtains the original environment instruction; no teacher answers or labels"}
    report = {"status": "PASSED_CPU", "measurement": "Unicode characters/messages/action signatures; NOT tokenizer tokens",
              "tokenizer_validation": "NOT_RUN", "current_model_failure_analysis": "NOT_RUN", "sources_sha256": hashes,
              "split_counts": {key: len(ids) for key, ids in split_ids.items()}, "pairwise_overlap_ids": overlaps,
              "excluded_original_grpo_ids": sorted(set(original_ids) - grpo_train_ids),
              "sft_train": summarize([row for row in features if row["task_id"] in sft_train], labels),
              "sft_dev": summarize([row for row in features if row["task_id"] in sft_dev], labels),
              "grpo": {"train_prompts_characters": distribution(sum(len(message.get("content") or "") for message in row["prompt"]) for row in clean.to_pylist()),
                       "task_difficulty": "UNAVAILABLE: no probe/length labels; do not infer from SFT labels",
                       "trajectories": "UNAVAILABLE: task prompts are not model rollouts"},
              "provenance": {"teacher_model_metadata": sft_meta.get("teacher_model"),
                             "teacher_revision": "UNRESOLVED", "raw_collection_replay": "NOT_VERIFIED",
                             "collector": "scripts/collect_sft_data.py", "merge": "scripts/merge_sft_pure_v4.py",
                             "labeler": "scripts/label_sft_difficulty.py",
                             "grpo_metadata_contains_replacement_characters": "\ufffd" in metadata_path.read_text(encoding="utf-8"),
                             "limitations": ["Teacher name and selection outcomes are metadata assertions, not an independent replay of raw collection.",
                                             "Difficulty/constraint risk fields are teacher annotations, not audited ground-truth difficulty.",
                                             "Equal action signatures alone do not prove runtime no-progress; revisits may be legitimate.",
                                             "Sanitized teacher tool text is not a substitute for live evidence-coverage diagnostics."]}}
    return report, features, tasks, development


def freeze_development(directory: Path, tasks: list[dict], manifest: dict) -> str:
    task_bytes = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in tasks).encode("utf-8")
    manifest = {**manifest, "task_manifest_sha256": hashlib.sha256(task_bytes).hexdigest()}
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    expected = {"tasks.jsonl": task_bytes, "manifest.json": manifest_bytes}
    if directory.exists() and any(directory.iterdir()):
        if set(p.name for p in directory.iterdir()) != set(expected) or any((directory / name).read_bytes() != content for name, content in expected.items()):
            raise ValueError("refusing to overwrite changed common development manifest")
        return "VERIFIED_REUSE"
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in expected.items():
        (directory / name).write_bytes(content)
    return "FROZEN"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--grpo-train", type=Path, default=ROOT / "outputs/derived/grpo-no-sft-dev/train.parquet")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--development-dir", type=Path, help="freeze common SFT-dev IDs, with no teacher messages")
    parser.add_argument("--tokenizer-model", type=Path, help="optional local pinned snapshot; never downloads weights")
    parser.add_argument("--tokenizer-revision", help="40-hex revision of that local snapshot")
    parser.add_argument("--max-length", type=int, default=24576)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_length < 1:
        parser.error("max length must be positive")
    if args.tokenizer_revision and not args.tokenizer_model:
        parser.error("tokenizer revision requires tokenizer model")
    model_info = None
    if args.tokenizer_model:
        try:
            from scripts.model_artifacts import local_model_info
        except ModuleNotFoundError:
            from model_artifacts import local_model_info
        model_info = local_model_info(args.tokenizer_model, args.tokenizer_revision)
    if args.dry_run:
        print(json.dumps({"status": "PLANNED", "root": str(args.root), "tokenizer": model_info,
                          "max_length": args.max_length, "output": str(args.output_dir),
                          "model_or_tokenizer_loaded": False}, ensure_ascii=False, indent=2))
        return
    if model_info and model_info["execution_blockers"]:
        parser.error("; ".join(model_info["execution_blockers"]))
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("profile output must be new or empty")
    report, features, tasks, development = build_profile(args.root, args.grpo_train)
    token_report, token_rows = None, None
    if model_info:
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer
        from shopping_grpo.training.sft.preprocessing import load_preprocessing_components
        tokenizer, template, _ = load_preprocessing_components(
            str(args.tokenizer_model), AutoConfig, AutoTokenizer, AutoProcessor,
            revision=args.tokenizer_revision, local_files_only=True)
        token_report, token_rows = token_profile(args.root, tokenizer, template, max_length=args.max_length)
        token_report["model"] = model_info
        token_report["tokenizer_class"] = type(tokenizer).__name__
        token_report["template_class"] = type(template).__name__
        report["tokenizer_validation"] = "PROFILED" if all(
            g["unmeasured_records"] == 0 for g in token_report["groups"].values()) else "INCOMPLETE"
    if args.development_dir:
        report["development_freeze"] = freeze_development(args.development_dir, tasks, development)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "per_task.jsonl").write_text(''.join(json.dumps(row, ensure_ascii=False) + "\n" for row in features), encoding="utf-8")
    if token_report is not None:
        (args.output_dir / "token_summary.json").write_text(json.dumps(token_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "token_per_task.jsonl").write_text(''.join(json.dumps(r, ensure_ascii=False) + "\n" for r in token_rows), encoding="utf-8")
    lines = ["# Train/development data profile", "", f"Character/action profile; tokenizer status: {report['tokenizer_validation']}.",
             "Final-200 used only for integrity and ID isolation. No Final task profiling.", "", f"Split counts: {report['split_counts']}",
             f"Excluded original GRPO IDs: {report['excluded_original_grpo_ids']}", ""]
    for split in ("sft_train", "sft_dev"):
        item = report[split]
        lines.extend([f"## {split}", "", f"Actions: {item['distributions']['action_attempts']}",
                      f"Characters: {item['distributions']['characters']}",
                      f"Pooled tool character share: {item['tool_character_share_pooled']:.4f}",
                      f"Consecutive equal signatures: {item['consecutive_equal_signature_task_ids']}", ""])
        lines.append(f"Rows above exploratory threshold 20: {item['action_attempts_above_20']}/{item['rows']}")
    lines.extend(["## Provenance limits", ""] + [f"- {text}" for text in report["provenance"]["limitations"]])
    if token_report is not None:
        lines += ["", "## Real tokenizer profile", "", f"Status: {report['tokenizer_validation']}; no GPU/model validation.",
                  "Full distributions include overlong rejected rows. Unknown lengths make the exact fraction unavailable.",
                  "", "| Split | p50 | p90 | p95 | p99 | max | >24576 / all | exact fraction |", "|---|---|---|---|---|---|---|---|"]
        for name, group in token_report["groups"].items():
            d, over = group["full_tokens"], group["above_24576"]
            lines.append(f"| {name} | {d['p50']} | {d['p90']} | {d['p95']} | {d['p99']} | {d['max']} | {over['count']}/{over['denominator']} | {over['fraction']} |")
    (args.output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output_dir), "status": report["status"], "split_counts": report["split_counts"], "tokenizer": report["tokenizer_validation"]}, ensure_ascii=False))
    if report["tokenizer_validation"] == "INCOMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

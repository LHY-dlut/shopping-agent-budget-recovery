#!/usr/bin/env python3
"""Aggregate existing trajectory JSONL without model, simulator, or Judge calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shopping_grpo.evaluation.summary import _is_strict_success, summarize_trajectories
from shopping_grpo.evaluation.paired import paired_binary_comparison

MODEL_ORDER = ("base", "sft", "sft_grpo", "sft_grpo_reward", "sft_grpo_dr", "sft_grpo_reward_dr")
MODEL_LABELS = set(MODEL_ORDER)


def operational_metrics(records: list[dict]) -> dict:
    """Keep observed telemetry denominators; never synthesize unlogged costs."""
    def observed(values):
        values = [value for value in values if value is not None]
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("cost/coverage telemetry must be finite non-negative numbers")
        return {"observed_count": len(values), "sum": sum(values) if values else None,
                "mean": sum(values) / len(values) if values else None}
    calls = [call for row in records for call in row.get("completion_calls") or []]
    details = [((row.get("terminal_result") or {}).get("reward_detail") or {}) for row in records]
    return {"recorded_tasks": len(records), "denominator_note": "Observed telemetry only; missing tasks/costs are not imputed as zero.",
            "elapsed_seconds": observed(row.get("elapsed_seconds") for row in records),
            "action_attempts": observed(row.get("action_attempts") for row in records),
            "executed_tool_steps": observed(len(row["steps"]) if isinstance(row.get("steps"), list) else None for row in records),
            "completion_call_seconds": observed(call.get("elapsed_seconds") for call in calls),
            "evidence_coverage": observed(detail.get("evidence_coverage") for detail in details),
            "model_usage": {key: observed((call.get("usage") or {}).get(key) for call in calls)
                            for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "gpu_cost": None, "gpu_cost_status": "NOT_MEASURED_BY_EVALUATION_AGGREGATOR"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def aggregate(task_manifest: Path, runs: dict[str, Path], *, synthetic: bool,
              bootstrap_samples: int = 2000, bootstrap_seed: int = 20261009) -> tuple[dict, list[dict]]:
    tasks = read_jsonl(task_manifest)
    expected = [int(row["task_id"]) for row in tasks]
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("task manifest is empty or has duplicate IDs")
    if not runs:
        raise ValueError("at least one model run is required")
    if task_manifest.resolve() == (ROOT / "data/development/tasks.jsonl").resolve():
        manifest = json.loads((task_manifest.parent / "manifest.json").read_text(encoding="utf-8"))
        if synthetic or len(expected) != manifest["tasks"] or sorted(expected) != manifest["task_ids"] or hashlib.sha256(task_manifest.read_bytes()).hexdigest() != manifest["task_manifest_sha256"]:
            raise ValueError("common development manifest/hash mismatch")
    if task_manifest.resolve() == (ROOT / "data/evaluation/tasks.jsonl").resolve():
        if synthetic:
            raise ValueError("synthetic fixture cannot use Final-200 Clean")
        metadata = json.loads((ROOT / "data/evaluation/metadata.json").read_text(encoding="utf-8"))
        if len(expected) != metadata["tasks"] or hashlib.sha256(task_manifest.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError("Final-200 Clean manifest/hash mismatch")
    indexed = {}
    per_task = []
    summaries = {}
    for label, path in runs.items():
        if label not in MODEL_LABELS:
            raise ValueError(f"unsupported model label: {label}")
        records = read_jsonl(path)
        by_id = {}
        for record in records:
            if bool(record.get("synthetic_fixture")) != synthetic:
                raise ValueError(f"{label} synthetic fixture marker does not match aggregation mode")
            task_id = int(record["task_id"])
            if task_id not in expected:
                raise ValueError(f"{label} has unknown task_id {task_id}")
            if task_id in by_id:
                raise ValueError(f"{label} has duplicate task_id {task_id}")
            by_id[task_id] = record
        indexed[label] = by_id
        summaries[label] = summarize_trajectories(expected, records)
        summaries[label]["operational_metrics"] = operational_metrics(records)
        summaries[label]["attempt_status_counts"] = {status: 0 for status in ("missing", "timeout", "failed", "invalid", "not_judged")}
        summaries[label]["attempt_status_counts"]["not_judged"] = len(expected)
        for task_id in expected:
            item = by_id.get(task_id)
            detail = ((item or {}).get("terminal_result") or {}).get("reward_detail") or {}
            status = "missing" if item is None else str(item.get("status") or "unknown")
            if item and ((item.get("error") or {}).get("type") == "TimeoutError" or status == "timeout"):
                status = "timeout"
            invalid = item is not None and (item.get("infrastructure_invalid") is True or detail.get("reward_valid") is False)
            if status == "missing":
                summaries[label]["attempt_status_counts"]["missing"] += 1
            elif status == "timeout":
                summaries[label]["attempt_status_counts"]["timeout"] += 1
            if item is not None and (item.get("error") or status in {"error", "failed", "environment_release_failed"}):
                summaries[label]["attempt_status_counts"]["failed"] += 1
            if invalid:
                summaries[label]["attempt_status_counts"]["invalid"] += 1
            training = (item or {}).get("training_diagnostics") or {}
            per_task.append({
                "model": label, "task_id": task_id, "status": status,
                "strict_gold_success": bool(_is_strict_success(item)) if item else False,
                "reward_valid": detail.get("reward_valid") if item else None,
                "reward_type": detail.get("reward_type") if item else None,
                "final_reward": item.get("final_reward") if item else None,
                "infrastructure_invalid": invalid, "judge_status": "not_judged",
                "judge_score": None, "synthetic": synthetic,
                "training_reward": training.get("training_reward"),
                "training_reward_profile": training.get("training_reward_profile"),
                "efficiency_penalty": training.get("efficiency_penalty"),
                "action_attempts": (item or {}).get("action_attempts"),
                "evidence_coverage": detail.get("evidence_coverage"),
            })
    pairwise = {}
    for source, target in combinations([label for label in MODEL_ORDER if label in indexed], 2):
        if source not in indexed or target not in indexed:
            continue
        left, right = indexed[source], indexed[target]
        improved = [task_id for task_id in expected if _is_strict_success(right.get(task_id) or {}) and not _is_strict_success(left.get(task_id) or {})]
        regressed = [task_id for task_id in expected if _is_strict_success(left.get(task_id) or {}) and not _is_strict_success(right.get(task_id) or {})]
        pairwise[f"{source}_to_{target}"] = {
            "denominator": len(expected), "both_present": len(set(left) & set(right)),
            "improved_task_ids": improved, "regressed_task_ids": regressed,
            "success_rate_delta": summaries[target]["strict_success_rate"] - summaries[source]["strict_success_rate"],
            **paired_binary_comparison([bool(_is_strict_success(left.get(task_id) or {})) for task_id in expected],
                                       [bool(_is_strict_success(right.get(task_id) or {})) for task_id in expected],
                                       samples=bootstrap_samples, seed=bootstrap_seed),
        }
    report = {
        "schema_version": "shopping-offline-aggregation-v1", "evaluation_mode": "deterministic_only",
        "synthetic": synthetic, "validation_level": "CPU" if synthetic else "STATIC",
        "task_manifest": str(task_manifest.resolve()),
        "task_manifest_sha256": hashlib.sha256(task_manifest.read_bytes()).hexdigest(),
        "expected_tasks": len(expected), "judge_panel": None,
        "models": summaries, "pairwise": pairwise,
    }
    return report, per_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, help="LABEL=PATH; labels: " + ", ".join(sorted(MODEL_LABELS)))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true", help="fixture-only mode")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261009)
    args = parser.parse_args()
    runs = {}
    for item in args.run:
        if "=" not in item:
            parser.error("--run requires label=PATH")
        label, raw_path = item.split("=", 1)
        if label in runs:
            parser.error(f"duplicate model label: {label}")
        runs[label] = Path(raw_path)
    output = args.output_dir.resolve()
    if args.synthetic and not output.is_relative_to((ROOT / "outputs/fixtures").resolve()):
        raise SystemExit("synthetic output must be under outputs/fixtures")
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"output must be new or empty: {output}")
    report, per_task = aggregate(args.tasks, runs, synthetic=args.synthetic,
                                 bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.bootstrap_seed)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output / "per_task.jsonl").open("w", encoding="utf-8") as stream:
        for row in per_task:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "per_task.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_task[0]))
        writer.writeheader()
        writer.writerows(per_task)
    lines = ["# Offline deterministic report", "", f"Synthetic fixture: {args.synthetic}",
             f"Expected tasks: {report['expected_tasks']}", "Judge: not_judged (no scores)", ""]
    for label, summary in report["models"].items():
        lines.append(f"- {label}: strict {summary['strict_successes']}/{summary['expected_tasks']}; missing {len(summary['missing_tasks'])}")
    lines.extend(["", "## Paired task comparisons", "", "| Pair | Improved | Regressed | Tied | Delta | 95% paired task CI |", "|---|---:|---:|---:|---:|---|"])
    for pair, item in report["pairwise"].items():
        ci = item["paired_task_bootstrap"]
        lines.append(f"| {pair} | {item['improved']} | {item['regressed']} | {item['tied']} | {item['success_rate_delta']:.4f} | [{ci['lower']:.4f}, {ci['upper']:.4f}] |")
    lines.extend(["", "Intervals resample paired tasks, with missing/failed attempts treated as non-success.",
                  "They do not measure training-seed variability. Degenerate fixtures provide no evidence of model effectiveness.",
                  "Pairwise significance is exploratory; multiple comparisons are not adjusted."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "expected_tasks": report["expected_tasks"],
                      "synthetic": args.synthetic, "evaluation_mode": "deterministic_only"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

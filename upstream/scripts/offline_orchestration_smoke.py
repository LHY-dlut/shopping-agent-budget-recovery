#!/usr/bin/env python3
"""OFFLINE_ORCHESTRATION_TEST: synthetic runner through run state and aggregation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from scripts.run_control import ROOT, RunRecord
except ModuleNotFoundError:
    from run_control import ROOT, RunRecord


def fixture_trajectory(task_id: int, outcome: str) -> dict:
    success = outcome == "gold_purchase"
    timeout = outcome == "timeout"
    detail = {
        "reward_version": "shopsimulator-reward-v3",
        "reward_type": outcome,
        "reward_valid": not timeout,
        "purchase_success": success,
        "termination_reason": outcome,
        "terminal_utility": 1.0 if success else -0.5,
        "weighted_score": 1.0 if success else 0.0,
    }
    return {"task_id": task_id, "status": "timeout" if timeout else "done",
            "done": not timeout, "steps": [{"tool_name": "scripted_search"}],
            "final_reward": 1.0 if success else -0.5,
            "terminal_result": {"done": not timeout, "over": not timeout, "reward_detail": detail},
            "synthetic_fixture": True, "actor": "fake_actor", "environment": "scripted_feedback"}


def worker(config_path: Path, tasks_path: Path, output_path: Path) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    tasks = [json.loads(line)["task_id"] for line in tasks_path.read_text(encoding="utf-8").splitlines()]
    with output_path.open("w", encoding="utf-8") as stream:
        for task_id in tasks:
            outcome = config["scripted_feedback"][str(task_id)]
            stream.write(json.dumps(fixture_trajectory(task_id, outcome), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        if not args.config or not args.tasks or not args.output:
            parser.error("worker needs --config, --tasks, --output")
        worker(args.config, args.tasks, args.output)
        return
    record = RunRecord(stage="offline-orchestration", output_root=ROOT / "outputs/fixtures/runs",
                       synthetic=True, validation_level="CPU",
                       config={"fixture": "OFFLINE_ORCHESTRATION_TEST", "task_ids": [101, 102, 103]})
    directory = record.directory
    config_path = directory / "config.json"
    tasks_path = directory / "tasks.jsonl"
    trajectory_path = directory / "fake_actor.jsonl"
    config_path.write_text(json.dumps({"scripted_feedback": {
        "101": "gold_purchase", "102": "wrong_purchase", "103": "timeout"}}, indent=2) + "\n", encoding="utf-8")
    tasks_path.write_text(''.join(json.dumps({"task_id": task_id}) + "\n" for task_id in (101, 102, 103)), encoding="utf-8")
    record.run([sys.executable, str(Path(__file__).resolve()), "--worker", "--config", str(config_path),
                "--tasks", str(tasks_path), "--output", str(trajectory_path)], name="fake-actor")
    aggregate_dir = directory / "aggregate"
    record.run([sys.executable, str(ROOT / "scripts/aggregate_offline.py"), "--tasks", str(tasks_path),
                "--run", f"base={trajectory_path}", "--output-dir", str(aggregate_dir), "--synthetic"],
               name="aggregate")
    summary = json.loads((aggregate_dir / "summary.json").read_text(encoding="utf-8"))
    if summary["expected_tasks"] != 3 or summary["models"]["base"]["strict_successes"] != 1:
        record.transition("FAILED", failure="synthetic aggregation contract mismatch")
        raise SystemExit("synthetic aggregation contract mismatch")
    record.artifact("per_task", aggregate_dir / "per_task.jsonl")
    record.artifact("summary", aggregate_dir / "summary.json")
    record.transition("SUCCEEDED")
    print(json.dumps({"fixture_run": str(directory), "status": "SUCCEEDED",
                      "validation_level": "CPU", "synthetic": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()

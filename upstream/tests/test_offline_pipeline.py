"""Offline planning, lineage, process and aggregation contracts; no model calls."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.aggregate_offline import aggregate
from scripts.run_control import RunRecord
from scripts.run_sft_curriculum import main as sft_main
from scripts.service_control import port_free, service_plan
from scripts.export_grpo import build_plan as export_plan
from scripts.plan_pipeline import build_plan as pipeline_plan
from scripts.train_grpo import DEFAULT_MODEL, DEFAULT_TRAIN_DATA, build_command, parse_args, plan_command

ROOT = Path(__file__).resolve().parents[1]


def trajectory(task_id, kind="gold_purchase"):
    success = kind == "gold_purchase"
    return {"task_id": task_id, "synthetic_fixture": True,
            "status": "done" if kind != "timeout" else "timeout",
            "done": kind != "timeout", "final_reward": 1.0 if success else -1.0,
            "steps": [], "terminal_result": {"done": kind != "timeout", "over": kind != "timeout",
            "reward_detail": {"reward_version": "shopsimulator-reward-v3", "reward_type": kind,
                              "reward_valid": kind != "timeout", "purchase_success": success,
                              "termination_reason": kind}}}


class OfflinePipelineTest(unittest.TestCase):
    def test_grpo_plan_uses_derived_data_and_blocks_execution_without_model(self):
        with patch.object(sys, "argv", ["train_grpo.py", "--dry-run"]):
            args = parse_args()
        self.assertEqual(args.model, DEFAULT_MODEL)
        self.assertEqual(args.train_data, DEFAULT_TRAIN_DATA)
        with patch("subprocess.Popen", side_effect=AssertionError("must not spawn")):
            command, env, blockers = plan_command(args)
            self.assertIn("verl.trainer.main_ppo", command)
            self.assertEqual(Path(env["GRPO_TRAIN_FILE"]), DEFAULT_TRAIN_DATA)
            self.assertTrue(any("merged model" in error for error in blockers))
            self.assertTrue(any("UNRESOLVED" in error for error in blockers))
            with self.assertRaises(SystemExit):
                build_command(args)

    def test_full_pipeline_and_smoke_plan_do_not_load_or_spawn(self):
        with patch("subprocess.Popen", side_effect=AssertionError("must not spawn")):
            plan = pipeline_plan()
            smoke = pipeline_plan(smoke=True)
        self.assertEqual([item["stage"] for item in plan["sft_stages"]], ["a", "b", "c"])
        self.assertEqual(Path(plan["sft_merged_for_grpo"]), Path(plan["grpo"]["model"]))
        self.assertEqual(Path(plan["grpo"]["train_data"]), DEFAULT_TRAIN_DATA)
        self.assertEqual(len(smoke["sft_stages"]), 1)
        self.assertIsNone(smoke["sft_stages"][0]["merge_argv"])
        self.assertIn("trainer.total_training_steps=2", smoke["grpo"]["argv"])
        self.assertTrue(export_plan(ROOT / "not-a-checkpoint", ROOT / "outputs/unused")["execution_blockers"])

    def test_sft_execute_requires_revision_before_model_or_process(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sys, "argv", ["run_sft_curriculum.py", "--output-root", directory]), \
                    patch("subprocess.Popen", side_effect=AssertionError("must not spawn")):
                with self.assertRaisesRegex(SystemExit, "base-revision"):
                    sft_main()

    def test_service_plan_and_port_collision_are_read_only(self):
        plan = service_plan("environment")
        self.assertIn("start_environment.sh", plan["argv"][1])
        with socket.socket() as listening:
            listening.bind(("127.0.0.1", 0))
            self.assertFalse(port_free("127.0.0.1", listening.getsockname()[1]))

    def test_derived_parquet_is_exact_original_minus_two_dev_tasks(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, str(ROOT / "scripts/prepare_grpo_clean_split.py"),
                            "--output-dir", str(Path(directory) / "derived")], cwd=ROOT,
                           capture_output=True, check=True)
            original = pq.read_table(ROOT / "data/grpo/train.parquet")
            current = pq.read_table(Path(directory) / "derived/train.parquet")
            ids = [int(row["task_id"]) for row in original["extra_info"].to_pylist()]
            expected = original.filter(pa.array([task_id not in {7682, 14953} for task_id in ids]))
            self.assertEqual(current.num_rows, 998)
            self.assertTrue(current.equals(expected))
            self.assertEqual(set(ids) - {int(row["task_id"]) for row in current["extra_info"].to_pylist()}, {7682, 14953})

    def test_aggregator_keeps_missing_timeout_and_full_paired_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = root / "tasks.jsonl"
            tasks.write_text(''.join(json.dumps({"task_id": n}) + "\n" for n in (1, 2, 3)), encoding="utf-8")
            base = root / "base.jsonl"
            sft = root / "sft.jsonl"
            base.write_text(json.dumps(trajectory(1)) + "\n" + json.dumps(trajectory(2, "timeout")) + "\n", encoding="utf-8")
            sft.write_text(json.dumps(trajectory(1, "wrong_purchase")) + "\n" + json.dumps(trajectory(3)) + "\n", encoding="utf-8")
            report, rows = aggregate(tasks, {"base": base, "sft": sft}, synthetic=True)
            self.assertEqual(report["models"]["base"]["strict_success_rate"], 1 / 3)
            self.assertEqual(report["models"]["base"]["missing_tasks"], [3])
            self.assertEqual(report["pairwise"]["base_to_sft"]["denominator"], 3)
            self.assertEqual(report["pairwise"]["base_to_sft"]["both_present"], 1)
            self.assertEqual(report["pairwise"]["base_to_sft"]["improved_task_ids"], [3])
            self.assertEqual(report["pairwise"]["base_to_sft"]["regressed_task_ids"], [1])
            self.assertEqual(next(row for row in rows if row["model"] == "base" and row["task_id"] == 2)["status"], "timeout")
            self.assertIsNone(report["judge_panel"])
            self.assertTrue(all(row["judge_score"] is None and row["synthetic"] for row in rows))
            base.write_text(base.read_text(encoding="utf-8") + json.dumps(trajectory(1)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                aggregate(tasks, {"base": base}, synthetic=True)
            base.write_text(json.dumps(trajectory(99)) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                aggregate(tasks, {"base": base}, synthetic=True)
            with self.assertRaisesRegex(ValueError, "synthetic fixture marker"):
                aggregate(tasks, {"base": base}, synthetic=False)

    def test_run_record_preserves_unicode_argv_failure_and_timeout(self):
        with tempfile.TemporaryDirectory(prefix="购物 agent ") as directory:
            root = Path(directory)
            record = RunRecord(stage="fixture", output_root=root, config={"seed": 7}, synthetic=True,
                               validation_level="CPU")
            with self.assertRaises(subprocess.CalledProcessError):
                record.run([sys.executable, "-c", "import sys; sys.exit(7)"], name="failed")
            saved = json.loads(record.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "FAILED")
            self.assertEqual(saved["commands"][0]["exit_code"], 7)
            timeout = RunRecord(stage="fixture", output_root=root, config={}, synthetic=True)
            with self.assertRaises(subprocess.TimeoutExpired):
                timeout.run([sys.executable, "-c", "import time; time.sleep(10)"], timeout_seconds=0.2,
                            name="timeout")
            self.assertEqual(json.loads(timeout.path.read_text(encoding="utf-8"))["status"], "FAILED")

    def test_run_record_cancellation_terminates_only_owned_child(self):
        class FakeProcess:
            pid = 424242
            returncode = None
            terminated = False
            waits = 0

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.waits += 1
                if self.waits == 1:
                    raise KeyboardInterrupt
                return self.returncode

            def terminate(self):
                self.terminated = True
                self.returncode = -15

        with tempfile.TemporaryDirectory() as directory:
            record = RunRecord(stage="fixture", output_root=Path(directory), config={}, synthetic=True)
            process = FakeProcess()
            with patch("scripts.run_control.subprocess.Popen", return_value=process), \
                    self.assertRaises(KeyboardInterrupt):
                record.run(["fake", "actor"], name="cancelled")
            self.assertTrue(process.terminated)
            self.assertEqual(json.loads(record.path.read_text(encoding="utf-8"))["status"], "CANCELLED")

    def test_run_record_spawn_failure_is_terminal_and_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            record = RunRecord(stage="fixture", output_root=Path(directory), config={}, synthetic=True)
            with patch("scripts.run_control.subprocess.Popen", side_effect=FileNotFoundError("actor missing")), \
                    self.assertRaisesRegex(FileNotFoundError, "actor missing"):
                record.run(["missing-actor"], name="actor")
            saved = json.loads(record.path.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "FAILED")
            self.assertIn("could not start", saved["failure"])

    def test_OFFLINE_ORCHESTRATION_TEST_creates_marked_artifacts(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/offline_orchestration_smoke.py")],
                                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
        entry = json.loads(result.stdout)
        run_dir = Path(entry["fixture_run"])
        manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((run_dir / "aggregate/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "SUCCEEDED")
        self.assertTrue(manifest["synthetic"])
        self.assertEqual(manifest["validation_level"], "CPU")
        self.assertEqual(summary["expected_tasks"], 3)
        self.assertEqual(summary["models"]["base"]["strict_successes"], 1)
        self.assertEqual(summary["evaluation_mode"], "deterministic_only")


if __name__ == "__main__":
    unittest.main()

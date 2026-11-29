"""Offline acceptance for mask delivery, source synchronization and the portable bundle."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import launch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / "upstream"


class MixtureAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = launch.read(HERE / "data/manifest.json")
        cls.plan = launch.read(HERE / "ready/training-plan.json")
        cls.core = launch.shared(HERE / "ready", cls.plan)
        cls.rows = {arm: [json.loads(s) for s in (HERE / "data" / (arm + ".jsonl")).read_text("utf-8").splitlines()]
                    for arm in ("control", "paired")}

    def project(self, path):
        path.mkdir()
        plan = deepcopy(self.plan)
        for name in ("pyproject.toml", "uv.lock"):
            (path / name).write_text("unchanged-" + name)
            plan["protected_config"][name] = launch.sha(path / name)
        for rel in plan["source_updates"]:
            dest = path / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(subprocess.check_output(["git", "-C", str(REPO), "show", "HEAD:" + rel]))
        return plan

    def test_equal_input_mixture_restores_cross_sources_and_stops(self):
        a, b = self.rows["control"], self.rows["paired"]
        self.assertEqual(len(a), 144)
        self.assertEqual(Counter(r["training_category"] for r in a), {"replay":72, "buy":24, "navigate":24, "stop":24})
        for left, right in zip(a, b):
            self.assertEqual(left, {k:v for k,v in right.items() if k != "supervised_message_indices"})
            if right["training_category"] == "replay":
                self.assertNotIn("supervised_message_indices", right)
            else:
                self.assertEqual(right["supervised_message_indices"], [len(right["messages"]) - 1])
        selected = self.m["selected_recovery"]
        recovered = set(self.m["recovered_overlength_cases"])
        self.assertLessEqual(recovered, {r["pair"] for r in selected if r["tool"] == "prev_page"})
        self.assertGreaterEqual(sum(r["route"] == "cross_product" and r["tool"] == "open_product" for r in selected), 5)
        self.assertEqual(sum(r["tool"] == "finish_without_purchase" for r in selected), 24)

    def test_sources_and_target_products_remain_disjoint(self):
        m = self.m
        self.assertFalse(set(m["train_sources"]) & set(m["fresh_sources"] + m["old_dev_sources"] + m["old24_sources"]))
        cases = [json.loads(s) for s in (HERE / "native/cases.private.jsonl").read_text("utf-8").splitlines()]
        targets = {}
        for split in ("pilot_train", "fresh_holdout"):
            targets[split] = {c[n]["asin"] for c in cases if c["split"] == split for n in ("expensive", "cheap")}
        self.assertFalse(targets["pilot_train"] & targets["fresh_holdout"])
        curriculum = launch.read(REPO / "data/sft_curriculum/manifest.json")
        training = {i for b in curriculum["buckets"].values() for i in b["train_task_ids"]}
        self.assertLessEqual(set(m["train_sources"] + m["fresh_sources"]), training)
        final_ids = {json.loads(s)["task_id"] for s in (REPO / "data/evaluation/tasks.jsonl").read_text("utf-8").splitlines()}
        self.assertFalse(set(m["train_sources"] + m["fresh_sources"]) & final_ids)
        self.assertEqual(len(m["fresh_order"]), 36)
        self.assertEqual(len(set(m["fresh_order"])), 36)

    def test_pinned_tokenizer_loader_honors_every_message_mask(self):
        from make_data import TextProcessor
        from shopping_grpo.training.sft.dataset import load_supervised_examples
        proc = TextProcessor()
        for arm in ("control", "paired"):
            examples, stats = load_supervised_examples(HERE / "data" / (arm + ".jsonl"), proc, 8192, proc)
            expected = self.m["arms"][arm]
            self.assertEqual(stats, {"total":144, "kept":144, "dropped":0})
            self.assertEqual(sum(len(e["input_ids"]) for e in examples), expected["input_tokens"])
            self.assertEqual(sum(v != -100 for e in examples for v in e["labels"]), expected["labeled_tokens"])
            if arm == "paired":
                for row, e in zip(self.rows[arm], examples):
                    if row["training_category"] == "replay":
                        continue
                    text = proc.tokenizer.decode([v for v in e["labels"] if v != -100], skip_special_tokens=False)
                    tool = row["messages"][-1]["tool_calls"][0]["function"]["name"]
                    self.assertIn(tool, text)
                    self.assertNotIn("observation_version", text)

    def test_source_patch_is_scoped_idempotent_and_preserves_dependency_config(self):
        with tempfile.TemporaryDirectory(prefix="中文 空格 ") as tmp:
            project = Path(tmp) / "project"
            plan = self.project(project)
            original_config = {n:(project/n).read_bytes() for n in ("uv.lock", "pyproject.toml")}
            result = launch.apply_sources(project, HERE / "ready", plan, "fixture")
            self.assertEqual(result["status"], "APPLIED")
            for rel, spec in plan["source_updates"].items():
                self.assertEqual(launch.sha(project / rel), spec["after"])
                self.assertEqual(launch.sha(Path(result["backup"]) / rel), spec["before"])
            self.assertEqual(launch.apply_sources(project, HERE / "ready", plan, "fixture")["status"], "ALREADY_APPLIED")
            self.assertTrue(all((project/n).read_bytes() == b for n,b in original_config.items()))

    def test_unknown_server_edit_and_write_failure_do_not_leave_partial_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            plan = self.project(project)
            rels = list(plan["source_updates"])
            before = {r:(project/r).read_bytes() for r in rels}
            (project/rels[-1]).write_text("a server change")
            with self.assertRaisesRegex(ValueError, "differs"):
                launch.apply_sources(project, HERE/"ready", plan, "edited")
            self.assertEqual((project/rels[0]).read_bytes(), before[rels[0]])
            (project/rels[-1]).write_bytes(before[rels[-1]])
            replace = launch.replace_bytes
            calls = 0
            def interrupted(target, content):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("simulated second-file failure")
                return replace(target, content)
            with patch.object(launch, "replace_bytes", side_effect=interrupted):
                with self.assertRaises(OSError):
                    launch.apply_sources(project, HERE/"ready", plan, "interrupted")
            self.assertTrue(all((project/r).read_bytes() == b for r,b in before.items()))

    def test_bundle_integrity_and_smoke_isolation(self):
        ready = HERE / "ready"
        archive = ready / "recovery-mix-v1.tar.gz"
        self.assertEqual(launch.sha(archive), (ready/(archive.name+".sha256")).read_text().split()[0])
        members = launch.read(ready / "files.json")
        with tarfile.open(archive) as tar:
            self.assertEqual(set(tar.getnames()), {"recovery-mix-v1/"+n for n in members})
            for n,h in members.items():
                self.assertEqual(hashlib.file_digest(tar.extractfile("recovery-mix-v1/"+n), "sha256").hexdigest(), h)
            self.assertFalse(any(Path(n).name in ("uv.lock","pyproject.toml") for n in tar.getnames()))
        cmd = launch.command_plan(self.core, self.plan, Path("/project"), Path("/bundle"), "fixture", "paired", 18122, smoke=True)
        self.assertIsNone(cmd["merge"])
        self.assertIn("smoke-paired", cmd["output"])
        self.assertEqual(cmd["train"][cmd["train"].index("--max-steps")+1], "2")
        self.assertEqual(cmd["expected_rows"], 4)

    def test_plan_and_help_never_import_model_runtime_or_connect(self):
        with tempfile.TemporaryDirectory(prefix="中文 空格 ") as tmp:
            root = Path(tmp)
            (root/"sitecustomize.py").write_text(
                "import builtins,socket\n"
                "old=builtins.__import__\n"
                "def guarded(n,*a,**kw):\n"
                " if n.split('.')[0] in {'torch','transformers','vllm','peft'}: raise RuntimeError('model import blocked')\n"
                " return old(n,*a,**kw)\n"
                "builtins.__import__=guarded\n"
                "def blocked(*a,**kw): raise RuntimeError('network blocked')\n"
                "socket.create_connection=blocked\nsocket.socket.connect=blocked\n", encoding="utf-8")
            env = dict(os.environ, PYTHONPATH=str(root), PYTHONUTF8="1")
            for args in (["--help"], ["plan", "--arm", "paired", "--plan-file", str(HERE/"ready/training-plan.json"),
                                     "--project", str(root/"没有模型")]):
                r = subprocess.run([sys.executable, str(HERE/"launch.py"), *args], env=env, capture_output=True, text=True, timeout=20)
                self.assertEqual(r.returncode, 0, r.stderr)
            r = subprocess.run([sys.executable, str(HERE/"launch.py"), "fit", "--arm", "paired",
                                "--plan-file", str(HERE/"ready/training-plan.json"), "--project", str(root/"没有模型")],
                               env=env, capture_output=True, text=True, timeout=20)
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("model import blocked", r.stderr)

    def test_shared_child_propagates_failure_and_targets_only_its_cancelled_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(subprocess.CalledProcessError):
                self.core.child([sys.executable, "-c", "raise SystemExit(7)"], root, dict(os.environ),
                                root/"failure.log", self.core.time.time()+20)
            class FakeProcess:
                pid = 12345
                calls = 0
                def wait(self, timeout=None):
                    self.calls += 1
                    if self.calls == 1:
                        raise KeyboardInterrupt()
                    return -15
                def poll(self):
                    return None
            with (
                patch.object(self.core.subprocess, "Popen", return_value=FakeProcess()),
                patch.object(self.core.os, "killpg", create=True) as stop,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    self.core.child(["owned-only"], root, {}, root/"cancel.log", self.core.time.time()+20)
                stop.assert_called_once_with(12345, self.core.signal.SIGTERM)


if __name__ == "__main__":
    unittest.main(verbosity=2)

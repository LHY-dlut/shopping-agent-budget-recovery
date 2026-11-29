"""Native CPU integration with a clearly identified fake actor and frozen task accounting."""
import json
from pathlib import Path
import tempfile
import time
import unittest

import evaluate_mix as mix


class NativeEvaluationAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k, cls.evidence = mix.kernel("fresh")
        cls.server, _ = cls.k.start_server()
        cls.policy = mix.module_from(Path(mix.agents.__file__), "fixture_acceptance_actor")

    @classmethod
    def tearDownClass(cls):
        cls.server.search_engine.close()

    def fixture(self, sink):
        public, private = self.evidence[1:3]
        by_text = {r["text"]:r["id"] for r in public}
        current = None
        calls = None
        def send(payload, timeout):
            nonlocal current, calls
            self.assertEqual(payload["model"], self.policy.ALIAS)
            self.assertNotIn("witness", json.dumps(payload))
            text = payload["messages"][1]["content"].rsplit("\n", 1)[0]
            tid = by_text[text]
            if tid != current:
                current = tid
                w = private[tid]["witness"]
                calls = iter(w["actions"][w["fork_after"]:])
            name, args = next(calls)
            sink.append(name)
            return {"model":self.policy.ALIAS,"choices":[{"finish_reason":"tool_calls","message":{
                "role":"assistant","content":None,"tool_calls":[{"id":"fake_"+str(len(sink)),"type":"function",
                    "function":{"name":name,"arguments":json.dumps(args)}}]}}]}
        return send

    def collect(self, root, transport, limit):
        self.k.collect("paired", "checkout", False, self.server, self.evidence, root, limit, time.monotonic()+60,
                       (self.policy, transport, {"id":self.policy.ALIAS,"root":"synthetic-fixture","synthetic":True},
                        "synthetic-fixture-only"))

    def test_real_environment_feedback_and_resume_keep_first_attempts(self):
        with tempfile.TemporaryDirectory(prefix="中文 fixtures ") as tmp:
            root = Path(tmp)
            sent = []
            self.collect(root, self.fixture(sent), 3)
            self.assertTrue(sent)
            dest = root/"checkout/paired"
            rows = [mix.read(p) for p in dest.glob("*.json")]
            self.assertEqual(len(rows),3)
            self.assertTrue(all(r["score"]["correct"] for r in rows))
            self.assertEqual({r["score"]["verdict"] for r in rows},{"verified_purchase","verified_abstain"})
            def forbidden(*args):
                raise AssertionError("a completed task was retried")
            self.collect(root, forbidden, 3)
            report = mix.summary(root,["paired"],"fresh")
            stats = report["checkout"]["paired"]["all"]
            self.assertEqual(stats["finished"],3)
            self.assertEqual(stats["frozen"],36)
            self.assertIsNone(stats["correct_fraction"])
            self.assertEqual(stats["statuses"]["missing"],33)

    def test_timeout_and_cancellation_are_saved_and_propagated(self):
        baseline = len(self.server.goals)
        for error, status in ((self.policy.ProbeError("timeout","injected timeout"),"timeout"),
                              (KeyboardInterrupt(),"cancelled")):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                def failed(*args):
                    raise error
                root = Path(tmp)
                with self.assertRaises(RuntimeError):
                    self.collect(root, failed, 1)
                row = mix.read(next((root/"checkout/paired").glob("*.json")))
                self.assertEqual(row["status"],status)
                self.assertFalse(row["score"]["correct"])
                self.assertEqual(len(self.server.goals),baseline)

    def test_existing_result_cannot_be_reused_by_a_different_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.collect(root,self.fixture([]),1)
            path = next((root/"checkout/paired").glob("*.json"))
            row = mix.read(path)
            row["actor_id"] = "a-different-model"
            path.write_text(json.dumps(row),encoding="utf-8")
            with self.assertRaises(ValueError):
                self.collect(root,self.fixture([]),1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

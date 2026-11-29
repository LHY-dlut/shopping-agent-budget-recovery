import time
import unittest
from copy import deepcopy
from unittest.mock import patch
import paired_sft as pilot


class CheckpointPolicy(unittest.TestCase):
    def test_model_card_and_completion_keep_checkpoint_identity(self):
        manifest, public, truth = pilot.base.panel()
        self.assertEqual(pilot.base.locked(manifest), "33f3e74a407146f0b132284967b2790155a6345c41bf202145d13a4702ffd5d6")
        policy = pilot.actor("fixture-session", "standard")
        client = policy.LocalVllm(18122)
        expected = {"id":policy.ALIAS,"root":policy.MODEL_ROOT,"parent":None,"max_model_len":40960}
        with patch.object(client,"request",return_value={"data":[expected]}):
            self.assertEqual(client.identify(),expected)
        with patch.object(client,"request",return_value={"data":[dict(expected,id=pilot.base.ALIAS)]}):
            with self.assertRaises(policy.ProbeError):
                client.identify()
        self.assertNotEqual(policy.ALIAS,pilot.base.ALIAS)
        self.assertEqual(policy.PROMPT,pilot.base.PROMPT)
        self.assertEqual(policy.DECODE,pilot.base.DECODE)
        self.assertEqual(policy.TOOLS,pilot.base.TOOLS)
        server,_=pilot.base.start_server()
        try:
            tid=manifest["canary"][0]; t=truth[tid]
            goal=deepcopy(server.goals[t["source"]]); goal.update(deepcopy(t["goal_patch"]))
            script=pilot.base.fixture_transport(t["witness"]["actions"])
            def send(payload,timeout):
                self.assertEqual(payload["model"],policy.ALIAS)
                answer=script(payload,timeout)
                return dict(answer,model=policy.ALIAS)
            with pilot.base.episode(server,goal) as env:
                policy.play_chat(public[tid],env,send,[],time.monotonic()+30)
                self.assertTrue(pilot.base.score(server,t,goal,env.terminal,env.trace,"completed")["verified"])
            with pilot.base.episode(server,goal) as env:
                with self.assertRaisesRegex(policy.ProbeError,"different model ID"):
                    policy.play_chat(public[tid],env,pilot.base.fixture_transport(t["witness"]["actions"]),[],time.monotonic()+30)
        finally:
            server.search_engine.close()

if __name__=="__main__":
    unittest.main()

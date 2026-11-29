"""CPU contracts for the new data, public budget guard, and future model entry."""
import gzip
import json
from pathlib import Path
import socket
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

import evaluate_recovery as ev
import gpu_pilot
import summarize
from recovery_protocol import (brief, budget_veto, decision_prefix, grade, initial, message_pair, native_goal, public_cap)
from propose import fresh_train


class RecoveryChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man,cls.public,cls.private,cls.cases=ev.panel()
        cls.server,_=ev.start_server()
        cls.plan=ev.read_json(ev.HERE/"ready/training-plan.json")
        cls.pid=ev.signature(ev.protocol(cls.man))
        cls.sample=next(c for c in cls.cases.values() if c["route"]=="cross_product")

    @classmethod
    def tearDownClass(cls):
        cls.server.search_engine.close()

    def test_source_isolation_and_frozen_denominator(self):
        m=self.man
        self.assertEqual(len(m["dev_order"]),len(set(m["dev_order"])))
        self.assertEqual(len(m["dev_order"]),3*len(self.cases))
        self.assertFalse(set(m["active_train_sources"])&set(m["dev_sources"]))
        self.assertEqual(m["target_asin_overlap"],0)
        self.assertLessEqual(set(m["active_train_sources"]+m["dev_sources"]),fresh_train())
        official=ev.read_json(ev.REPO/"data/sft_curriculum/manifest.json")["buckets"].values()
        self.assertFalse(set(m["dev_sources"]) & {i for v in official for i in v["validation_task_ids"]})
        self.assertEqual(ev.read_json(ev.LOCK),ev.protocol(m))

    def test_budget_is_the_only_training_intervention(self):
        dataset=ev.DATA
        control=ev.read_jsonl(dataset/"control.jsonl");paired=ev.read_jsonl(dataset/"paired.jsonl")
        self.assertEqual(len(control),len(paired))
        changed=0
        for a,b in zip(control,paired):
            self.assertEqual((a["task_id"],a["trajectory_id"],a["tools"]),(b["task_id"],b["trajectory_id"],b["tools"]))
            self.assertEqual(a["messages"][:1]+a["messages"][2:],b["messages"][:1]+b["messages"][2:])
            ta,tb=[r["messages"][1]["content"] for r in (a,b)]
            if ta!=tb:
                ca,cb=public_cap(ta),public_cap(tb)
                self.assertGreater(ca,cb)
                self.assertEqual(ta.replace(f"总价不超过{ca:g}元","CAP"),tb.replace(f"总价不超过{cb:g}元","CAP"))
                changed+=1
        self.assertEqual(changed,len(self.man["train"]))
        self.assertEqual(self.man["arms"]["control"]["assistant_tokens"],self.man["arms"]["paired"]["assistant_tokens"])

    def test_same_public_fork_three_different_outcomes(self):
        c=self.sample; pages=set()
        for cell,proposed in (("within","verified_purchase"),("switch","verified_purchase"),("neither","verified_abstain")):
            text=brief(c,cell)
            with ev.episode(self.server,native_goal(self.server,c,text)) as env:
                decision_prefix(env,c); pages.add(ev.signature(env.obs))
                ev.rule("recover",text,env)
                result=grade(self.server,c,text,env)
                self.assertTrue(result["correct"])
                self.assertEqual(result["verdict"],proposed)
                if cell=="switch":self.assertEqual(result["bought_offer"],"cheap")
        self.assertEqual(len(pages),1)

    def test_guard_blocks_overspend_before_side_effect_and_accepts_equality(self):
        c=self.sample;text=brief(c,"switch")
        with ev.episode(self.server,native_goal(self.server,c,text)) as env:
            decision_prefix(env,c);n=len(env.trace)
            wrapped=ev.ObservedSession(env,text,True)
            with self.assertRaisesRegex(ValueError,"超过"):ev.execute(wrapped,"buy_now",{})
            self.assertIsNone(env.terminal);self.assertEqual(len(env.trace),n)
            self.assertTrue(wrapped.attempts[0]["blocked"])
            self.assertIsNone(budget_veto(f"总价不超过{env.obs['selected_price']:g}元",env.obs))
            self.assertTrue(budget_veto(text,dict(env.obs,selected_price=None)))

    def test_abstaining_with_only_one_quote_is_not_a_verified_stop(self):
        c=self.sample
        for cell,reason in (("switch","false_abstain"),("neither","unverified_abstain")):
            text=brief(c,cell)
            with ev.episode(self.server,native_goal(self.server,c,text)) as env:
                decision_prefix(env,c);ev.rule("veto_stop",text,env)
                score=grade(self.server,c,text,env)
                self.assertFalse(score["correct"]);self.assertEqual(score["verdict"],reason)

    def test_model_wire_keeps_full_public_history_and_handles_guard_feedback(self):
        from run_pairs import fixture_transport
        c=self.sample;text=brief(c,"switch")
        truth=next(t for t in self.private.values() if t["pair"]==c["id"] and t["cell"]=="switch")
        w=truth["witness"];calls=[["buy_now",{}],*w["actions"][w["fork_after"]:]]
        scripted=fixture_transport(calls)
        sent=[]
        def transport(payload,timeout):
            sent.append(payload["messages"])
            self.assertEqual(payload["model"],ev.agents.ALIAS)
            self.assertNotIn("source_id",json.dumps(payload))
            return scripted(payload,timeout)
        with ev.episode(self.server,native_goal(self.server,c,text)) as env:
            history=initial(text,env.obs);decision_prefix(env,c)
            for i,s in enumerate(env.trace,1):history.extend(message_pair(i,s["tool"],s["args"],s["observation"]))
            observer=ev.ObservedSession(env,text,True);records=[]
            ev.play(ev.agents,transport,text,observer,history,records,time.monotonic()+30)
            self.assertEqual(sent[0],history)
            self.assertIn("超过",sent[1][-1]["content"])
            self.assertEqual(len(records),len(calls));self.assertTrue(records[0]["rejected"])
            self.assertEqual(grade(self.server,c,text,env)["bought_offer"],"cheap")

    def test_archive_and_offline_command_planning(self):
        ready=ev.HERE/"ready";arc=ready/"budget-recovery-v1.tar.gz"
        self.assertEqual(gpu_pilot.sha(arc),(ready/(arc.name+".sha256")).read_text().split()[0])
        with tarfile.open(arc) as f:
            self.assertEqual({Path(n).name for n in f.getnames()},{"training-plan.json","control.jsonl","paired.jsonl","gpu_pilot.py"})
        with patch.object(gpu_pilot.subprocess,"Popen",side_effect=AssertionError),patch.object(socket,"create_connection",side_effect=AssertionError):
            c=gpu_pilot.commands(self.plan,Path("/root/autodl-tmp/shopping-agent"),Path("/bundle"),"isolated","paired",18122)
        self.assertIn(self.man["parent_merged"],c["train"])
        self.assertEqual(c["train"][c["train"].index("--max-steps")+1],str(self.man["optimizer_steps"]))
        self.assertEqual(c["expected_rows"],len(self.man["train"])*2)
        self.assertEqual(c["serve"][-1],c["merge"][c["merge"].index("--output")+1])

    def test_wrong_checkpoint_and_mixed_results_fail_closed(self):
        m=self.man;h=gpu_pilot.sha(ev.DATA/"manifest.json")
        receipt=dict(schema="budget-recovery-model-v1",run_id="fixture",arm="parent",alias="budget-recovery-fixture-parent",
                     model_path=m["parent_merged"],weight_sha256=m["parent_weight_sha256"],parent_sha256=m["parent_weight_sha256"],
                     base_revision=m["parent_revision"],dataset_manifest=h)
        gpu_pilot.check_receipt(receipt,"parent",m,h)
        with self.assertRaises(ValueError):gpu_pilot.check_receipt(dict(receipt,weight_sha256="0"*64),"parent",m,h)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=root/"home/first";r.mkdir(parents=True)
            (r/"unknown.json").write_text(json.dumps({"id":"unknown"}))
            with self.assertRaises(ValueError):summarize.load_rows(root,"home","first",m,self.private,self.pid)
        self.assertIsNone(summarize.metrics({},m["dev_order"])["correct_fraction"])
        self.assertEqual(summarize.metrics({},m["dev_order"])["statuses"]["missing"],len(m["dev_order"]))

    def test_original_request_is_separate_from_derived_purchase_contract(self):
        high,low=ev.read_json(ev.HERE/"native/original-scope-witnesses.json")
        self.assertEqual(high["fork_hash"],low["fork_hash"])
        self.assertEqual([r["terminal"]["native_outcome"] for r in (high,low)],["valid_alternative_purchase","gold_purchase"])
        self.assertTrue(high["reward_valid"] and low["reward_valid"])
        self.assertNotIn(6549,self.man["active_train_sources"]+self.man["dev_sources"])


if __name__=="__main__":unittest.main(verbosity=2)

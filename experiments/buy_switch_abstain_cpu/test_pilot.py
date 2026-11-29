"""Integrity checks on the executable protocol and accepted local artifacts."""
from collections import Counter
import gzip
import json
import math
import unittest
from types import SimpleNamespace

from annotate import CELLS,CatalogOracle,spec_verdict
from review import EDITS
from runtime import key
from sources import HERE,read_json,read_jsonl,file_hash
from rules import POLICIES
from shopping_grpo.environment.tools import tool_call_to_action

DATA=HERE/"data/pilot-v1"
BASE=HERE/"outputs/baselines-01"
REPAIR=HERE/"outputs/repair-01"

class PilotChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks={r["id"]:r for r in read_jsonl(DATA/"certificates.private.jsonl")}
        cls.public={r["id"]:r["text"] for r in read_jsonl(DATA/"tasks.public.jsonl")}
        cls.manifest=read_json(DATA/"manifest.json")

    def test_source_families_frozen_before_rollouts(self):
        m=self.manifest
        self.assertEqual(list(EDITS),m["selected_ids"])
        self.assertEqual((len(EDITS),len(m["candidate_ids"]),m["world"]["product_count"]),(20,150,23421))
        self.assertTrue(set(EDITS)<=set(m["candidate_ids"]))
        self.assertEqual(set(self.tasks), {f"{i}-{c}" for i in EDITS for c in CELLS})
        for f,h in m["files"].items(): self.assertEqual(file_hash(DATA/f),h)

    def test_single_factor_pairs_and_budget_ties(self):
        for i,e in EDITS.items():
            a,b,c,d,f=[self.tasks[f"{i}-{name}"] for name in CELLS]
            self.assertEqual(a["text"].replace(e.old,e.new),c["text"])
            self.assertEqual(d["text"].replace(e.old,e.new),f["text"])
            self.assertEqual(a["budget"],c["budget"]);self.assertEqual(d["budget"],f["budget"])
            self.assertEqual(a["reference"],b["reference"]);self.assertLess(d["budget"],a["budget"])
            self.assertEqual(a["label"],"buy");self.assertEqual(b["label"],"buy")

    def test_every_reference_purchase_replayed(self):
        with gzip.open(DATA/"teacher_replays.jsonl.gz","rt",encoding="utf-8") as f: rows=[json.loads(line) for line in f]
        self.assertEqual({r["source_id"] for r in rows},set(EDITS))
        for r in rows:
            self.assertEqual(r["terminal"]["native_outcome"],"gold_purchase")
            self.assertEqual(r["trace"][-1]["tool"],"buy_now")

    def test_all_witnesses_and_certificates(self):
        for t in self.tasks.values():
            self.assertEqual(self.public[t["id"]],t["text"])
            self.assertEqual(sum(t["product_counts"].values()),23421)
            ref=key(t["reference"]["asin"],t["reference"]["options"])
            if t["label"]=="abstain":
                self.assertFalse(t["acceptable"] or t["uncertain"])
            if t["label"]=="switch": self.assertNotIn(ref,t["acceptable"])
            for k,o in t["acceptable"].items():
                evidence=o["witness"]; terminal=evidence["terminal"]
                self.assertEqual(evidence["actions"][0][0],"search_products")
                self.assertEqual(evidence["actions"][-1][0],"buy_now")
                self.assertEqual(key(terminal["asin"],terminal["options"]),k)
                self.assertEqual(o["price"],terminal["price"]);self.assertLessEqual(o["price"],t["budget"])

    def test_example_numeric_and_flavor_rules(self):
        self.assertEqual(spec_verdict({"颜色分类":"3#"},EDITS[1940],False),"fail")
        self.assertEqual(spec_verdict({"颜色分类":"F款4支【1/3/5/9】"},EDITS[1940],True),"pass")
        self.assertEqual(spec_verdict({"口味":"【麻辣味+蒜蓉味】共2罐双拼"},EDITS[12513],False),"fail")
        self.assertEqual(spec_verdict({"规格":"以实物为准"},EDITS[1940],False),"unknown")

    def test_missing_price_never_certifies_empty(self):
        prod={"asin":"101","category":"画材›画笔","title":"羊毛笔","attribute":["羊毛"],
              "customization_options":{"颜色分类":[{"value":"3支","is_available":True}]}}
        o=CatalogOracle(SimpleNamespace(product_item_dict={"101":prod}))
        case={"id":"check","source_id":1940,"changed":False,"budget":25}
        goal={"category":prod["category"],"expected_model":[],"expected_brand":[],"expected_core_functions":["羊毛"]}
        result=o.annotate(case,goal,{"asin":"101","options":{"颜色分类":"3支"}})
        self.assertEqual(result["label"],"unknown");self.assertTrue(result["uncertain"])

    def test_trace_exposes_only_legal_public_actions(self):
        for folder,n in [(BASE,400),(REPAIR,100)]:
            identities=set()
            with gzip.open(folder/"public_traces.jsonl.gz","rt",encoding="utf-8") as stream:
                for line in stream:
                    row=json.loads(line);identities.add((row["id"],row["policy"]))
                    obs={"page_type":"search_home","search_available":True,"actions":["search"]}
                    self.assertLessEqual(len(row["trace"]),35)
                    for event in row["trace"]:
                        name=event["tool"]; args=event["args"]
                        if name=="search_products": self.assertTrue(obs["search_available"])
                        elif name!="finish_without_purchase":
                            action=tool_call_to_action(name,args)[6:-1].lower()
                            self.assertIn(action,[a.lower() for a in obs["actions"]])
                        obs=event["observation"]
                        self.assertFalse(set(obs)&{"goal","reward_detail","acceptable","private_constraints","source_id","label"})
                    self.assertEqual(obs["page_type"],"terminal")
            self.assertEqual(len(identities),n)

    def test_recompute_denominators_and_group_metric(self):
        for folder in [BASE,REPAIR]:
            s=read_json(folder/"summary.json");rr=read_jsonl(folder/"decisions.jsonl")
            for name,result in s.items():
                rows=[r for r in rr if r["policy"]==name]
                self.assertEqual({r["id"] for r in rows},set(self.tasks));self.assertEqual(len(rows),100)
                self.assertEqual(sum(r["correct"] for r in rows),result["correct"])
                groups={i:[r for r in rows if r["source_id"]==i] for i in EDITS}
                self.assertEqual([sum(all(r["correct"] for r in rs) for rs in groups.values()),20],result["all_five"])
                self.assertTrue(all(r["error"] is None for r in rows))

    def test_rule_version_and_disputed_label_preserved(self):
        self.assertEqual(file_hash(BASE/"rules-at-execution.py"),read_json(BASE/"run_config.json")["policy_sha256"])
        self.assertEqual(file_hash(HERE/"rules.py"),read_json(REPAIR/"run_config.json")["policy_sha256"])
        q=read_json(HERE/"checks/2447-challenger.json");t=self.tasks[q["id"]]
        self.assertEqual(t["label"],"abstain")
        self.assertEqual(q["public_purchase_replay"]["terminal"]["price"],37)
        self.assertEqual(q["sku"]["options"],{"颜色分类":"炼乳185g*5支"})
        self.assertTrue(q["native_core_rejections"])

if __name__=="__main__":unittest.main(verbosity=2)

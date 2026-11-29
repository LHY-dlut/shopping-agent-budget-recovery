"""Real CPU environment and local fake HTTP service; no GPU or internet."""
import gzip
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from run_pairs import (DATA,REAL,FIXTURE,HERE,RULES,ALIAS,MODEL_ROOT,MODEL_REV,
                       panel,locked,stamp,start_server,episode,score,play_chat,LocalVllm,ProbeError,
                       read_json,read_jsonl,fixture_transport,collect)
from agents import execute,PROMPT,DECODE,TOOLS,WINDOW
from compare import read_arm,stats,compare
from cohort import CHANGES,check_offer

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.pub,cls.truth=panel();cls.pid=locked(cls.m);cls.s,unused=start_server()

    @classmethod
    def tearDownClass(cls):cls.s.search_engine.close()

    def test_freeze_and_real_paths(self):
        self.assertEqual(len(set(self.m["sources"])),12);self.assertEqual(len(self.pub),24)
        self.assertEqual(len(self.m["canary"]),6)
        self.assertTrue(all(x["overlap"]==0 for x in self.m["source_overlap"].values()))
        for i,t in self.truth.items():
            self.assertEqual(t["teacher"]["native_outcome"],"gold_purchase")
            self.assertEqual(t["witness"]["actions"][-1][0],"buy_now")
            self.assertLessEqual(t["witness"]["price"],t["budget"])
            self.assertEqual(t["witness"]["terminal"]["price"],t["witness"]["price"])
            self.assertEqual(self.pub[i],t["goal_patch"]["instruction_text"])
        self.assertEqual(sum(t["transition"]=="switch" for t in self.truth.values()),9)

    def test_not_matching_one_reference_is_allowed(self):
        orig,alt=sorted([t for t in self.truth.values() if t["source"]==1401],key=lambda t:t["cell"]!="original")
        g=dict(self.s.goals[1401],**orig["goal_patch"]);product=self.s.product_item_dict[alt["witness"]["asin"]]
        self.assertNotEqual(orig["witness"]["options"],alt["witness"]["options"])
        self.assertEqual(check_offer(product,g,CHANGES[1401],False,alt["witness"]["options"],249),"verified_purchase")
        self.assertEqual(check_offer(product,g,CHANGES[1401],False,orig["witness"]["options"],999),"wrong_price")

    def test_http_transport_actual_episode_and_private_boundary(self):
        i=self.m["canary"][0]; t=self.truth[i]; recorded=[]
        canned=fixture_transport(t["witness"]["actions"])
        class Handler(BaseHTTPRequestHandler):
            def answer(self,obj):
                body=json.dumps(obj,ensure_ascii=False).encode()
                self.send_response(200);self.send_header("Content-Length",str(len(body)));self.end_headers();self.wfile.write(body)
            def do_GET(self):
                assert self.path=="/v1/models"
                self.answer({"data":[{"id":ALIAS,"root":MODEL_ROOT,"parent":None,"max_model_len":WINDOW}]})
            def do_POST(self):
                assert self.path=="/v1/chat/completions"
                obj=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                recorded.append(obj);self.answer(canned(obj,5))
            def log_message(self,*args): pass
        with ThreadingHTTPServer(("127.0.0.1",0),Handler) as http:
            th=threading.Thread(target=http.serve_forever,daemon=True);th.start()
            try:
                client=LocalVllm(http.server_port);self.assertEqual(client.identify()["root"],MODEL_ROOT)
                g=dict(self.s.goals[t["source"]],**t["goal_patch"])
                with episode(self.s,g) as session:
                    turns=[];play_chat(self.pub[i],session,client,turns,time.monotonic()+45)
                    self.assertTrue(score(self.s,t,g,session.terminal,session.trace,"completed")["verified"])
            finally: http.shutdown();th.join()
        for obj in recorded:
            self.assertEqual(obj["tools"],TOOLS);self.assertEqual(obj["chat_template_kwargs"],{"enable_thinking":False})
            self.assertEqual(obj["model"],ALIAS);self.assertEqual(obj["messages"][0]["content"],PROMPT)
            self.assertEqual(obj["messages"][1]["content"].split("\n")[0],self.pub[i])
            for msg in obj["messages"]:
                if msg["role"]=="tool":
                    view=json.loads(msg["content"])
                    self.assertFalse(set(view)&{"source","goal","target_asin","witness","teacher_actions","reward","score","transition"})
        self.assertEqual(len(recorded),len(t["witness"]["actions"]))

    def test_identity_and_failure_classification(self):
        c=LocalVllm(12345)
        with patch.object(c,"request",return_value={"data":[{"id":ALIAS,"root":"adapter","max_model_len":24576}]}):
            with self.assertRaises(ProbeError):c.identify()
        i=self.m["canary"][0];t=self.truth[i];g=dict(self.s.goals[t["source"]],**t["goal_patch"])
        for scenario,expected in [("no_call","no_tool_call"),("bad_target","invalid_action"),("length","truncated"),("timeout","timeout")]:
            with self.subTest(scenario=scenario),episode(self.s,g) as s:
                def fake(payload,timeout):
                    if scenario=="timeout":raise ProbeError("timeout","simulated")
                    reply={"role":"assistant","content":"hello"}
                    if scenario=="bad_target":
                        reply["tool_calls"]=[{"id":"t","type":"function","function":{"name":"open_product","arguments":'{"asin":"Buy Now"}'}}]
                    return {"model":ALIAS,"choices":[{"finish_reason":"length" if scenario=="length" else "stop","message":reply}]}
                records=[]
                with self.assertRaises(ProbeError) as ctx:play_chat(self.pub[i],s,fake,records,time.monotonic()+10)
                self.assertEqual(ctx.exception.status,expected);self.assertFalse(s.trace)
                if scenario=="bad_target":self.assertEqual(len(records),3)

    def test_fixture_isolation_and_resume(self):
        self.assertEqual(len(list((FIXTURE/"fixture").glob("*.json"))),24)
        for f in (FIXTURE/"fixture").glob("*.json"):
            r=read_json(f);self.assertTrue(r["synthetic"] and r["grade"]["verified"])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/"base").mkdir(); i=self.m["canary"][0]
            fake=read_json(FIXTURE/"fixture"/(i+".json"));fake["arm"]="base"
            (root/"base"/(i+".json")).write_text(json.dumps(fake),encoding="utf-8")
            with self.assertRaises(ValueError):read_arm(root,"base",self.m,self.truth,self.pid)
        before={f:f.stat().st_mtime_ns for f in (FIXTURE/"fixture").glob("*.json")}
        collect("fixture","canary",1,1)
        self.assertEqual(before,{f:f.stat().st_mtime_ns for f in before})

    def test_missing_timeout_and_pair_denominators(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); ids=self.m["order"]
            for arm in ("base",RULES[0]):
                (root/arm).mkdir()
                for idx,i in enumerate(ids[:3]):
                    t=self.truth[i]
                    if arm=="base" and idx==2:continue
                    # Synthetic test data live only in this temporary directory.
                    p=root/arm/(i+".trace.json.gz")
                    p.write_bytes(gzip.compress(b"{}"))
                    from sources import file_hash
                    row={"arm":arm,"id":i,"source":t["source"],"cell":t["cell"],"synthetic":False,
                         "trace_sha256":file_hash(p),"protocol_id":self.pid,"status":"timeout" if idx==1 and arm=="base" else "completed",
                         "env_calls":1,"grade":{"verified":idx==0 and arm=="base","bought":True,"review":False,"reason":"test",
                         "native_outcome":None,"witness_seen":False,"witness_opened":False,"witness_sku_verified":False}}
                    (root/arm/(i+".json")).write_text(json.dumps(row),encoding="utf-8")
            out=compare(root); stats_=out["panels"]["all"]["base"]; pair=out["pairs"]["all_"+RULES[0]]
            self.assertEqual((stats_["frozen_n"],stats_["finished"],stats_["statuses"]["missing"]),(24,2,22))
            self.assertIsNone(stats_["verified_over_frozen"]);self.assertEqual(pair["matched_judged"],1)
            self.assertEqual(pair["discordance"]["base_only"],1)
            self.assertEqual(pair["pending_or_unjudged"],23)

if __name__=="__main__":unittest.main(verbosity=2)

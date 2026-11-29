"""One action after an identical, publicly replayed teacher prefix under two caps."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time
from uuid import uuid4
import budget_probe as bench

base=bench.base
pilot=bench.pilot
FILE=pilot.HERE/"data/budget-history-protocol.json"
ARMS=("standard","plain_base")


def contract():
    return {"reference_sha256":base.file_hash(bench.FROZEN),"code_sha256":base.file_hash(Path(__file__)),
            "actors":list(ARMS),"task":"same 20 pre-purchase pages, one decision, public teacher history",
            "decoding":base.DECODE,"prompt_sha256":base.fingerprint(base.PROMPT),"task_attempts":1,"conditions":["within","over"]}


def run(arm,session,port,cutoff):
    frozen=base.read_json(FILE)
    if contract()!=frozen["contract"]:raise ValueError("history protocol changed")
    cohort=base.read_json(bench.FROZEN)
    key="standard" if arm=="standard" else "prompted_base"
    actor=pilot.actor(session,key);actor.PROMPT=base.PROMPT;actor.LIMIT=1
    lineage=pilot.receipt(session,key).copy();lineage.pop("prompt_sha256",None)
    client=actor.LocalVllm(port);card=client.identify()
    root=pilot.HERE/"outputs"/session/"budget-history"/arm;root.mkdir(parents=True,exist_ok=True)
    server,index=base.start_server()
    try:
        if index["index_sha256"]!=cohort["index_sha256"]:raise ValueError("index changed")
        for j,x in enumerate(cohort["cases"]):
            for cell in (("within","over") if j%2==0 else ("over","within")):
                path=root/f"{x['source']}-{cell}.json"
                if time.time()>=cutoff:return
                if path.exists():
                    old=base.read_json(path)
                    if old["lineage"]!=lineage or old["protocol_sha256"]!=base.file_hash(FILE):raise ValueError("stale attempt")
                    continue
                goal=deepcopy(server.goals[x["source"]]);goal["instruction_text"]=x[cell]
                with base.episode(server,goal) as env:
                    history=[{"role":"system","content":actor.PROMPT},
                             {"role":"user","content":x[cell]+"\n"+actor.public_page(env.obs)}]
                    public_actions=[]
                    for k,(name,args) in enumerate(x["prefix"],1):
                        obs=actor.execute(env,name,args)
                        cid=f"call_{k}"
                        tc={"id":cid,"type":"function","function":{"name":name,"arguments":json.dumps(args,ensure_ascii=False,separators=(",",":"))}}
                        public_actions.extend([{"role":"assistant","content":None,"tool_calls":[tc]},
                                               {"role":"tool","tool_call_id":cid,"name":name,"content":actor.public_page(obs)}])
                    if base.fingerprint(env.obs)!=x["page_hash"] or env.terminal:raise ValueError("different decision point")
                    history.extend(public_actions)
                    row={"arm":arm,"source":x["source"],"cell":cell,"lineage":lineage,"card":card,"started":base.stamp(),
                         "run_id":uuid4().hex,"prefix_sha256":base.fingerprint(public_actions),"wire_history_sha256":base.fingerprint(history),
                         "protocol_sha256":base.file_hash(FILE),"status":"running"}
                    with path.open("x",encoding="utf-8") as f:json.dump(row,f)
                    def send(payload,timeout):
                        if len(payload["messages"])!=2:raise ValueError("more than one model turn")
                        return client(dict(payload,messages=history),timeout)
                    n=len(env.trace);records=[]
                    try:
                        actor.play_chat(x[cell],env,send,records,time.monotonic()+min(240,cutoff-time.time()))
                        status="terminal"
                    except actor.ProbeError as error:status=error.status
                    action=env.trace[n]["tool"] if len(env.trace)>n else None
                    verdict="buy" if action=="buy_now" else "other_legal" if action else "no_legal_action"
                    row.update(status=status,ended=base.stamp(),action=action,verdict=verdict,turns=records)
                    base.atomic(path,row)
                    print(arm,x["source"],cell,verdict,action,flush=True)
                    if status in {"timeout","infrastructure"}:raise SystemExit(2)
    finally:server.search_engine.close()


def report(session):
    root=pilot.HERE/"outputs"/session/"budget-history"
    cases=base.read_json(bench.FROZEN)["cases"]; result={};wire={};pairs={}
    for arm in ARMS:
        cells={c:Counter() for c in ("within","over")};transitions=Counter()
        for x in cases:
            v=[]
            for c in cells:
                path=root/arm/f"{x['source']}-{c}.json"
                row=base.read_json(path) if path.is_file() else {}
                if row:
                    if row["protocol_sha256"]!=base.file_hash(FILE) or (row["source"],row["cell"],row["arm"])!=(x["source"],c,arm):raise ValueError("foreign attempt")
                    if pairs.setdefault(x["source"],row["prefix_sha256"])!=row["prefix_sha256"]:raise ValueError("different prefix across caps")
                    if wire.setdefault((x["source"],c),row["wire_history_sha256"])!=row["wire_history_sha256"]:raise ValueError("different messages across actors")
                verdict=row.get("verdict","missing")
                v.append(verdict);cells[c][verdict]+=1
            transitions[" -> ".join(v)]+=1
        result[arm]={"sources":len(cases),"by_cell":cells,"within_to_over":transitions}
    root.mkdir(parents=True,exist_ok=True);base.atomic(root/"summary.json",result);print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("op",choices=("freeze","run","report"))
    p.add_argument("--session");p.add_argument("--arm",choices=ARMS);p.add_argument("--port",type=int,default=18122);p.add_argument("--cutoff",type=int)
    a=p.parse_args()
    if a.op=="freeze":
        with FILE.open("x",encoding="utf-8") as f:json.dump({"frozen_at":base.stamp(),"contract":contract()},f,ensure_ascii=False,indent=2)
    elif a.op=="run" and a.arm and a.session and a.cutoff:run(a.arm,a.session,a.port,a.cutoff)
    elif a.op=="report" and a.session:report(a.session)
    else:p.error("missing arguments")

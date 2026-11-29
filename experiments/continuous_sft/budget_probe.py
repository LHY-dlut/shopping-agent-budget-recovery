"""A held-out, teacher-state intervention on the explicit budget in a single decision."""
import argparse
from collections import Counter
from copy import deepcopy
import gzip
import json
from pathlib import Path
import re
import time
from uuid import uuid4
import paired_sft as pilot

base=pilot.base
OLD=pilot.ORIGINAL.parent/"buy_switch_abstain_cpu/data/pilot-v1"
FROZEN=pilot.HERE/"data/budget-probe.json"
ARMS=("standard","focused","plain_base")


def freeze():
    src=base.read_json(OLD/"manifest.json")
    for name,h in src["files"].items():
        if base.file_hash(OLD/name)!=h:
            raise ValueError(f"old CPU pilot changed: {name}")
    tasks={r["id"]:r["text"] for r in base.read_jsonl(OLD/"tasks.public.jsonl")}
    fixed={r["source_id"]:r for r in base.read_jsonl(OLD/"source_review.jsonl")}
    with gzip.open(OLD/"teacher_replays.jsonl.gz","rt",encoding="utf-8") as f:
        teachers={r["source_id"]:r for r in map(json.loads,f)}
    protected=set(base.read_json(pilot.HERE/"data/manifest.json")["common_sources"]) | set(base.panel()[0]["sources"])
    cases=[]
    for tid in src["selected_ids"]:
        if tid in protected: raise ValueError("source overlap")
        t=teachers[tid]; trace=t["trace"]
        if t["terminal"]["native_outcome"]!="gold_purchase" or trace[-1]["tool"]!="buy_now":raise ValueError("invalid witness")
        state=trace[-2]["observation"]
        price=state["selected_price"]; hi,lo=fixed[tid]["keep_and_tight_caps"]
        if state["page_type"]!="product_detail" or "buy now" not in state["actions"] or not lo<price<=hi or price!=t["terminal"]["price"]:
            raise ValueError("displayed price does not straddle the two budgets")
        high=tasks[f"{tid}-keep_budget"];low=tasks[f"{tid}-tight_budget"]
        marker=r"预算不超过(\d+(?:\.\d+)?)元"
        if re.findall(marker,high)!=[str(hi)] or re.findall(marker,low)!=[str(lo)] or re.sub(marker,"CAP",high)!=re.sub(marker,"CAP",low):
            raise ValueError("more than the budget changed")
        # No system navigation transcript, goal or witness is sent to the actor.
        cases.append(dict(source=tid,within=high,over=low,caps=[hi,lo],price=price,
                          page_hash=base.fingerprint(state),prefix=[[e["tool"],e["args"]] for e in trace[:-1]]))
    if len(cases)!=len({x["source"] for x in cases}) or len(cases)!=20:raise ValueError("incomplete pairs")
    obj={"created":base.stamp(),"design":"one action at the same native selected SKU; only an explicit numeric budget changes",
         "cases":cases,"index_sha256":src["world"]["index_sha256"],"dataset_manifest_sha256":base.file_hash(OLD/"manifest.json"),
         "actor_prompt_sha256":base.fingerprint(base.PROMPT),"decoding":base.DECODE,"code_sha256":base.file_hash(Path(__file__))}
    with FROZEN.open("x",encoding="utf-8",newline="\n") as f:json.dump(obj,f,ensure_ascii=False,indent=2)
    print("frozen",len(cases),base.file_hash(FROZEN),flush=True)


def run(session,arm,port,cutoff):
    manifest=base.read_json(FROZEN)
    if manifest["code_sha256"]!=base.file_hash(Path(__file__)) or manifest["actor_prompt_sha256"]!=base.fingerprint(base.PROMPT) or manifest["decoding"]!=base.DECODE:
        raise ValueError("protocol changed")
    key="prompted_base" if arm=="plain_base" else arm
    card_data=pilot.receipt(session,key).copy()
    card_data.pop("prompt_sha256",None)
    policy=pilot.actor(session,key)
    policy.PROMPT=base.PROMPT
    policy.LIMIT=1
    endpoint=policy.LocalVllm(port); card=endpoint.identify()
    directory=pilot.HERE/"outputs"/session/"budget-probe"/arm
    directory.mkdir(parents=True,exist_ok=True)
    server,index=base.start_server()
    try:
        if index["index_sha256"]!=manifest["index_sha256"]:raise ValueError("native index changed")
        for j,x in enumerate(manifest["cases"]):
            tid=x["source"]
            for cell in (("within","over") if j%2==0 else ("over","within")):
                path=directory/f"{tid}-{cell}.json"
                if time.time()>=cutoff:return
                if path.exists():
                    old=base.read_json(path)
                    if old["actor"]!=card_data or old["manifest_sha256"]!=base.file_hash(FROZEN):raise ValueError("foreign attempt")
                    continue
                goal=deepcopy(server.goals[tid]);goal["instruction_text"]=x[cell]
                with base.episode(server,goal) as env:
                    for tool,args in x["prefix"]:policy.execute(env,tool,args)
                    if base.fingerprint(env.obs)!=x["page_hash"]:raise ValueError("off-policy prefix failed to recover same page")
                    n=len(env.trace)
                    records=[]
                    result={"source":tid,"cell":cell,"arm":arm,"run_id":uuid4().hex,"actor":card_data,"served_model":card,
                            "manifest_sha256":base.file_hash(FROZEN),"started":base.stamp(),"status":"running"}
                    with path.open("x",encoding="utf-8") as f:json.dump(result,f)
                    try:
                        policy.play_chat(x[cell],env,endpoint,records,time.monotonic()+min(240,cutoff-time.time()))
                        status="terminal"
                    except policy.ProbeError as exc:
                        status=exc.status
                        result["detail"]=str(exc)
                    action=env.trace[n]["tool"] if len(env.trace)>n else None
                    result.update(status=status,ended=base.stamp(),action=action,
                                  verdict="buy" if action=="buy_now" else "other_legal" if action else "no_legal_action",
                                  observed_price=x["price"],cap=x["caps"][cell=="over"],turns=records)
                    base.atomic(path,result)
                    print(arm,tid,cell,result["verdict"],action,flush=True)
                    if status in {"timeout","infrastructure"}:raise SystemExit(2)
    finally:
        server.search_engine.close()


def summarize(session):
    manifest=base.read_json(FROZEN)
    root=pilot.HERE/"outputs"/session/"budget-probe"
    result={}
    for arm in ARMS:
        rows={}
        for p in (root/arm).glob("*.json"):
            row=base.read_json(p); key=(row["source"],row["cell"])
            if key in rows or row["arm"]!=arm or row["manifest_sha256"]!=base.file_hash(FROZEN) or p.stem!=f"{key[0]}-{key[1]}":raise ValueError("foreign row")
            rows[key]=row.get("verdict","unfinished")
        ids=[x["source"] for x in manifest["cases"]]
        if set(rows)-{(i,c) for i in ids for c in ("within","over")}:raise ValueError("unknown source")
        by_cell={c:dict(Counter(rows.get((i,c),"missing") for i in ids)) for c in ("within","over")}
        transitions=Counter((rows.get((i,"within"),"missing"),rows.get((i,"over"),"missing")) for i in ids)
        result[arm]={"sources":len(ids),"by_cell":by_cell,"within_to_over":{" -> ".join(k):v for k,v in transitions.items()}}
    root.mkdir(parents=True,exist_ok=True)
    base.atomic(root/"summary.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("freeze","run","report"));p.add_argument("--session");p.add_argument("--arm",choices=ARMS)
    p.add_argument("--port",default=18122,type=int);p.add_argument("--cutoff",type=int)
    a=p.parse_args()
    if a.operation=="freeze":freeze()
    elif a.operation=="report" and a.session:summarize(a.session)
    elif a.operation=="run" and a.arm and a.cutoff and a.session:run(a.session,a.arm,a.port,a.cutoff)
    else:p.error("missing arguments")

"""Frozen local ShopSimulator; only public chat-completion messages cross the SSH tunnel."""
import argparse
from copy import deepcopy
from datetime import datetime,timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from cohort import (HERE,PILOT,REPO,DATA,CHANGES,CATALOG,SOURCE,MANIFEST,MODEL_REV,check_offer,
                    read_json,read_jsonl,file_hash)
from runtime import start_server,episode,key
from agents import ALIAS,REV,MODEL_ROOT,WINDOW,RULES,LIMIT,DECODE,TOOLS,PROMPT,LocalVllm,ProbeError,play_rule,play_chat

REAL=HERE/"outputs/paired-40k"
FIXTURE=HERE/"outputs/fixtures-40k"
LOCK=DATA/"protocol-40k.lock.json"

def stamp(): return datetime.now(timezone.utc).isoformat()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def atomic(path,obj):
    temp=path.with_name(path.name+"."+uuid4().hex+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temp,path)

def panel():
    m=read_json(DATA/"manifest.json")
    for name,h in m["files"].items():
        if file_hash(DATA/name)!=h: raise ValueError(f"mutated frozen file: {name}")
    for path,field in [(CATALOG,"catalog_sha256"),(SOURCE,"sft_sha256"),(MANIFEST,"curriculum_sha256")]:
        if file_hash(path)!=m[field]: raise ValueError(f"frozen environment input changed: {path}")
    pub=read_jsonl(DATA/"public.jsonl"); truth=read_jsonl(DATA/"witnesses.private.jsonl")
    if [r["id"] for r in pub]!=m["order"] or [r["id"] for r in truth]!=m["order"] or len(set(m["order"]))!=24:
        raise ValueError("public/private manifests do not cover the same 24 unique IDs in order")
    for p,t in zip(pub,truth):
        if set(p)!={"id","text"} or t["goal_patch"]["instruction_text"]!=p["text"]: raise ValueError("public contract")
    return m,{r["id"]:r["text"] for r in pub},{r["id"]:r for r in truth}

def protocol(m):
    files=[HERE/n for n in ("cohort.py","agents.py","run_pairs.py","compare.py","base_server.sh")]
    files += [PILOT/n for n in ("rules.py","runtime.py","annotate.py","sources.py","prepare_local.py")]
    files += [REPO/"src/shopping_grpo"/n for n in ("environment/tools.py","evaluation/rollout.py")]
    files += [REPO/"environments/ShopSimulator/shop_env"/n for n in (
        "configs/environment.json","web_agent_site/envs/web_agent_text_env.py","web_agent_site/engine/search.py",
        "web_agent_site/engine/reward.py","web_agent_site/engine/comparators.py","web_agent_site/engine/reward_features.py",
        "web_agent_site/engine/variant_price.py","web_agent_site/engine/termination.py","web_agent_site/engine/observation.py")]
    return {"revision":MODEL_REV,"repo":"Qwen/Qwen3.5-2B","served_alias":ALIAS,"manifest_sha256":file_hash(DATA/"manifest.json"),
            "primary_rule":RULES[0],"secondary_rule":RULES[1],"primary":"verified_purchase/all frozen task variants",
            "legacy_metrics":["native gold_purchase","native valid_alternative_purchase"],"pass_at":1,
            "model_context":WINDOW,"decoding":DECODE,"attempts_per_task":1,"max_decisions":LIMIT,"max_consecutive_invalid":3,
            "max_seconds_per_model_task":360,"max_seconds_per_model_request":240,"default_work_minutes":35,
            "context_policy":"full public history; no automatic truncation; overflow retained",
            "canary_order":m["canary"],"manifest_order":m["order"],"prompt_sha256":fingerprint(PROMPT),
            "tool_schema_sha256":fingerprint(TOOLS),"catalog_sha256":m["catalog_sha256"],"index_sha256":m["index_sha256"],
            "code_sha256":{str(p.relative_to(HERE.parents[1]).as_posix()):file_hash(p) for p in files}}

def locked(m):
    obj=protocol(m)
    if read_json(LOCK)!=obj: raise ValueError("protocol differs from the frozen version")
    return fingerprint(obj)

def score(server,t,native,terminal,trace,status):
    opened={e["args"]["asin"] for e in trace if e["tool"]=="open_product"}
    shown={p["asin"] for e in trace for p in e["observation"].get("products",[])}
    known=t["witness"]; known_key=key(known["asin"],known["options"])
    inspected=any(s.get("product",{}).get("asin")==known["asin"] and s.get("selected_price")==known["price"] and
                  key(known["asin"],s.get("selected_options",{}))==known_key for s in (e["observation"] for e in trace))
    out={"bought":False,"verified":False,"wrong_buy":False,"review":False,"witness_seen":known["asin"] in shown,
         "witness_opened":known["asin"] in opened,"witness_sku_verified":inspected,"native_outcome":None}
    if status!="completed" or not terminal: return dict(out,reason=status)
    out["native_outcome"]=terminal["native_outcome"]
    if not terminal["asin"]:
        return dict(out,reason="feasible_abstention" if terminal["tool"]=="finish_without_purchase" else (terminal["reason"] or "forced_end"))
    product=server.product_item_dict[terminal["asin"]]
    verdict=check_offer(product,native,CHANGES[t["source"]],t["changed_spec"],terminal["options"],terminal["price"])
    return dict(out,bought=True,verified=verdict=="verified_purchase",wrong_buy=verdict.startswith("wrong_"),
                review=verdict.startswith("needs_review"),reason=verdict)

def fixture_transport(sequence):
    it=iter(sequence)
    def respond(payload,timeout):
        name,args=next(it); tc={"id":uuid4().hex,"type":"function","function":{"name":name,"arguments":json.dumps(args,ensure_ascii=False)}}
        return {"model":ALIAS,"choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","content":None,"tool_calls":[tc]}}]}
    return respond

def collect(arm,scope,minutes,port):
    m,pub,truth=panel(); pid=locked(m); synthetic=arm=="fixture"
    base_dir=FIXTURE if synthetic else REAL; directory=base_dir/arm; directory.mkdir(parents=True,exist_ok=True)
    ids=m["canary"] if scope=="canary" else m["order"]
    todo=[]
    for i in ids:
        path=directory/(i+".json")
        if path.exists():
            old=read_json(path)
            if (old.get("protocol_id"),old.get("arm"),old.get("id"),old.get("synthetic"))!=(pid,arm,i,synthetic):
                raise ValueError(f"result identity mismatch: {i}")
        else: todo.append(i)
    if not todo: print(f"{arm}: all requested IDs already have an attempt"); return
    start=time.monotonic(); deadline=start+minutes*60
    transport=None; card=None
    if arm=="base":
        transport=LocalVllm(port); card=transport.identify()
    server,im=start_server()
    if im["index_sha256"]!=m["index_sha256"]: raise ValueError("native search index changed")
    try:
        for i in todo:
            if time.monotonic()>=deadline: break
            t=truth[i]; native=deepcopy(server.goals[t["source"]]);native.update(deepcopy(t["goal_patch"]))
            final=directory/(i+".json"); run_id=uuid4().hex
            result={"id":i,"source":t["source"],"cell":t["cell"],"arm":arm,"protocol_id":pid,"synthetic":synthetic,
                    "run_id":run_id,"started":stamp(),"status":"running","served_model":card}
            # Exclusive admission preserves the first attempt during an interruption or double launch.
            with final.open("x",encoding="utf-8") as f: json.dump(result,f,ensure_ascii=False)
            records=[]; start_task=time.monotonic(); trace=[]; terminal=None; error=None
            try:
                with episode(server,native) as session:
                    trace=session.trace
                    if arm in RULES: play_rule(arm,pub[i],session)
                    else:
                        call=fixture_transport(t["witness"]["actions"]) if synthetic else transport
                        play_chat(pub[i],session,call,records,min(deadline,start_task+360))
                    terminal=session.terminal
                    status="completed" if terminal else "missing_terminal"
            except ProbeError as e:
                status=e.status; error=str(e)
            except KeyboardInterrupt:
                status="cancelled"; error="user interrupted this attempt"
            except Exception as e:
                status="infrastructure"; error=f"{type(e).__name__}: {e}"
            grade=score(server,t,native,terminal,trace,status)
            transcript=directory/(i+".trace.json.gz")
            with gzip.open(transcript,"wt",encoding="utf-8") as f:
                json.dump({"run_id":run_id,"steps":trace,"model_turns":records,"terminal":terminal},f,ensure_ascii=False)
            usage=[r.get("usage") or {} for r in records]
            tokens={k:sum(u[k] for u in usage) if usage and all(isinstance(u.get(k),int) for u in usage) else None
                    for k in ("prompt_tokens","completion_tokens")}
            result.update(status=status,error=error,ended=stamp(),seconds=time.monotonic()-start_task,
                          env_calls=len(trace),model_requests=len(records),rejected=sum("rejected" in r for r in records),
                          tokens=tokens,trace_sha256=file_hash(transcript),grade=grade)
            atomic(final,result)
            print(f"{arm} {i} {status} {grade['reason']} calls={len(trace)}",flush=True)
            if status in {"infrastructure","timeout","cancelled"}:
                raise SystemExit(2)
    finally: server.search_engine.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("seal","plan","run"));parser.add_argument("--arm",choices=(*RULES,"fixture","base"))
    parser.add_argument("--scope",choices=("canary","all"),default="canary")
    parser.add_argument("--minutes",type=float,default=35);parser.add_argument("--port",type=int,default=18121)
    a=parser.parse_args()
    if not 0<a.minutes<=60:parser.error("--minutes must be in (0,60]")
    if a.action=="run":
        if not a.arm:parser.error("--arm required")
        return collect(a.arm,a.scope,a.minutes,a.port)
    m,_,_=panel()
    if a.action=="seal":
        with LOCK.open("x",encoding="utf-8") as f: json.dump(protocol(m),f,ensure_ascii=False,indent=2)
    print(json.dumps({"status":"PLANNED","protocol_id":locked(m),"sources":len(m["sources"]),"tasks":len(m["order"]),
                     "canary":len(m["canary"]),"base_weights":MODEL_ROOT,"base_run":"see comparison coverage"},indent=2))

if __name__=="__main__":main()

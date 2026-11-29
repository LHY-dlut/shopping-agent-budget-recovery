"""Score new unguarded checkpoints on the unmodified 24-task A98 development protocol."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
import time
from uuid import uuid4
import evaluate_recovery as ev
import run_pairs as original


def run(arm,receipt,port,minutes,output):
    m,pub,truth=original.panel();pid=original.locked(m)
    policy,remote,card,actor_id=ev.model_endpoint(arm,port,receipt)
    directory=output/arm;directory.mkdir(parents=True,exist_ok=True)
    server,index=original.start_server();deadline=time.monotonic()+minutes*60
    try:
        if index["index_sha256"]!=m["index_sha256"]:raise ValueError("wrong native index")
        for oid in m["order"]:
            path=directory/(oid+".json")
            if path.exists():
                row=ev.read_json(path)
                if (row["id"],row["actor_id"],row["protocol_id"])!=(oid,actor_id,pid):raise ValueError("foreign attempt")
                if "trace_sha256" in row and row["trace_sha256"]!=ev.file_hash(directory/(oid+".trace.json.gz")):raise ValueError("corrupt trace")
                continue
            if time.monotonic()>=deadline:break
            t=truth[oid];g=deepcopy(server.goals[t["source"]]);g.update(deepcopy(t["goal_patch"]))
            row=dict(id=oid,arm=arm,actor_id=actor_id,protocol_id=pid,card=card,source=t["source"],cell=t["cell"],
                     run_id=uuid4().hex,status="running",synthetic=False)
            with path.open("x",encoding="utf-8") as f:json.dump(row,f)
            records=[];error=None;start=time.monotonic()
            with original.episode(server,g) as s:
                try:
                    policy.play_chat(pub[oid],s,remote,records,min(deadline,start+360))
                    status="completed" if s.terminal else "missing_terminal"
                except KeyboardInterrupt:status,error="cancelled","user interrupted"
                except Exception as e:status,error=getattr(e,"status","infrastructure"),str(e)
                grade=original.score(server,t,g,s.terminal,s.trace,status)
                archive=directory/(oid+".trace.json.gz")
                with gzip.open(archive,"wt",encoding="utf-8") as f:
                    json.dump(dict(run_id=row["run_id"],steps=s.trace,model_turns=records,terminal=s.terminal),f,ensure_ascii=False)
                row.update(status=status,error=error,grade=grade,seconds=time.monotonic()-start,env_calls=len(s.trace),
                           model_requests=len(records),trace_sha256=ev.file_hash(archive))
                ev.atomic(path,row)
            if status in ("cancelled","timeout","infrastructure"):break
    finally:server.search_engine.close()
    from compare import read_arm,stats
    results=read_arm(output,arm,m,truth,pid)
    if any(r["actor_id"]!=actor_id for r in results.values()):raise ValueError("mixed checkpoints")
    summary=stats(results,m["order"])
    ev.atomic(output/(arm+"-summary.json"),summary)
    print(summary)
    if summary["finished"]!=len(m["order"]) or any(r["status"] in ("cancelled","timeout","infrastructure") for r in results.values()):raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("op",choices=("plan","run"))
    p.add_argument("--arm",choices=ev.MODELS);p.add_argument("--receipt",type=Path);p.add_argument("--port",type=int,default=18122)
    p.add_argument("--minutes",type=float,default=20);p.add_argument("--output",type=Path,default=ev.HERE/"outputs/regression24")
    a=p.parse_args()
    if a.op=="plan":
        m,_,_=original.panel();print("PLANNED",original.locked(m),len(m["order"]),"tasks")
    elif not a.arm or not a.receipt or not 0<a.minutes<=60:p.error("supply --arm, --receipt and a valid time bound")
    elif a.output.resolve().is_relative_to(ev.EXP/"base_rule_pairs") or a.output.resolve().is_relative_to(ev.EXP/"continuous_sft"):
        p.error("regression output must be isolated from historical actors")
    else:run(a.arm,a.receipt,a.port,a.minutes,a.output)

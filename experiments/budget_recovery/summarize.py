"""Aggregate native attempts against every frozen task, including missing/invalid rows."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import evaluate_recovery as ev
from recovery_protocol import CELLS


def load_rows(root,start,arm,m,private,pid):
    out={}
    src=root/start/arm
    ids=set(m["dev_order"]);actor_id=None
    for p in src.glob("*.json"):
        r=ev.read_json(p);i=r["id"]
        if (i not in ids or i in out or p.stem!=i or (r["protocol_id"],r["arm"],r["start"],r["pair"],r["cell"],r["route"])!=
            (pid,arm,start,private[i]["pair"],private[i]["cell"],private[i]["route"])):
            raise ValueError(f"foreign, duplicate or mispaired row: {p}")
        if actor_id is not None and r["actor_id"]!=actor_id:raise ValueError("mixed actor identities")
        actor_id=r["actor_id"]
        if r["status"]!="running":
            trace=src/(i+".trace.json.gz")
            if ev.file_hash(trace)!=r["trace_sha256"]:raise ValueError("trace checksum mismatch")
            with gzip.open(trace,"rt",encoding="utf-8") as f:t=json.load(f)
            if t["run_id"]!=r["run_id"] or len(t["steps"])-t["prefix_steps"]!=r["policy_actions"]:raise ValueError("trace lineage mismatch")
        out[i]=r
    return out


def metrics(rows,ids):
    done=[rows[i] for i in ids if i in rows and "score" in rows[i]]
    count=sum(bool(r["score"]["correct"]) for r in done)
    return {"frozen":len(ids),"finished":len(done),"correct":count if done else None,
            "correct_fraction":count/len(ids) if len(done)==len(ids) else None,
            "executed_overspend":sum(r["score"]["overspent"] for r in done) if done else None,
            "overspend_attempts":sum(r["attempted_overspend"] for r in done) if done else None,
            "blocked_buys":sum(r["blocked_buys"] for r in done) if done else None,
            "false_abstentions":sum(r["score"]["verdict"]=="false_abstain" for r in done) if done else None,
            "actions_after_start":sum(r["policy_actions"] for r in done) if done else None,
            "outcomes":dict(Counter(r["score"]["verdict"] for r in done)),
            "native":dict(Counter(str(r["score"]["native"]) for r in done)),
            "statuses":dict(Counter(rows.get(i,{}).get("status","missing") for i in ids))}


def main(root,arms):
    m,_,private,_=ev.panel();frozen=ev.protocol(m)
    if frozen!=ev.read_json(ev.LOCK):raise ValueError("protocol changed")
    pid=ev.signature(frozen);ids=m["dev_order"]
    if len(set(arms))!=len(arms):raise ValueError("duplicate arm")
    panels={};paired={};by_task=[]
    for start in ("home","checkout"):
        panels[start]={};paired[start]={}
        actors={a:load_rows(root,start,a,m,private,pid) for a in arms}
        for arm,rows in actors.items():
            panels[start][arm]={"all":metrics(rows,ids)}
            for cell in CELLS:
                panels[start][arm][cell]=metrics(rows,[i for i in ids if private[i]["cell"]==cell])
            for route in ("cross_product","within_product"):
                panels[start][arm]["switch_"+route]=metrics(rows,[i for i in ids if private[i]["cell"]=="switch" and private[i]["route"]==route])
            for i in ids:
                r=rows.get(i,{});s=r.get("score",{});t=private[i]
                by_task.append([start,arm,i,t["pair"],t["route"],t["cell"],r.get("status","missing"),s.get("verdict"),
                                s.get("correct"),s.get("overspent"),s.get("native"),r.get("policy_actions"),r.get("blocked_buys")])
        for first,second in (("recover","veto_stop"),("paired","control"),("parent-guard","parent")):
            if first not in actors or second not in actors:continue
            counts=Counter()
            for i in ids:
                a,b=[actors[k].get(i,{}).get("score") for k in (first,second)]
                if a is None or b is None:counts["missing"]+=1
                else:counts["both" if a["correct"] and b["correct"] else "first_only" if a["correct"] else "second_only" if b["correct"] else "neither"]+=1
            paired[start][first+"_vs_"+second]=counts
    root.mkdir(parents=True,exist_ok=True)
    ev.atomic(root/"summary.json",{"protocol_id":pid,"panels":panels,"pairs":paired})
    with (root/"by_task.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["start","arm","id","pair","route","cell","status","outcome","correct","overspent","native","actions","blocked"])
        w.writerows(by_task)
    for start in panels:
        print(start,[(a,r["all"]["correct"],r["all"]["frozen"],r["all"]["executed_overspend"],r["all"]["false_abstentions"],
                       r["all"]["actions_after_start"]) for a,r in panels[start].items()])
    return panels


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,default=ev.HERE/"outputs/cpu")
    p.add_argument("--arms",nargs="+",choices=(*ev.RULES,*ev.MODELS,*[a+"-guard" for a in ev.MODELS]),default=list(ev.RULES))
    a=p.parse_args();main(a.output,a.arms)

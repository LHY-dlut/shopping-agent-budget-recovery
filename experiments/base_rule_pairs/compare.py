"""Compare by frozen ID and source. A missing actor has no measured score."""
import csv
from collections import Counter
from pathlib import Path
from run_pairs import HERE,REAL,RULES,panel,locked,read_json,file_hash,atomic

BAD_INFRA={"infrastructure","timeout","cancelled","context_limit","running","missing"}

def read_arm(root,arm,m,truth,pid):
    dest=root/arm
    rows={}
    if dest.exists():
        for p in dest.glob("*.json"):
            row=read_json(p); i=row["id"]
            if p.stem!=i or i not in truth or i in rows or row.get("arm")!=arm or row.get("protocol_id")!=pid or row.get("synthetic") is not False:
                raise ValueError(f"foreign, synthetic, unknown or duplicate result: {p}")
            if row.get("source")!=truth[i]["source"] or row.get("cell")!=truth[i]["cell"]: raise ValueError(f"family mismatch: {i}")
            if row["status"]!="running" and file_hash(dest/(i+".trace.json.gz"))!=row["trace_sha256"]: raise ValueError(f"trace mismatch: {i}")
            rows[i]=row
    return rows

def stats(rows,ids):
    available=[rows[i] for i in ids if i in rows and "grade" in rows[i]]
    successes=sum(r["grade"]["verified"] for r in available)
    bought=sum(r["grade"]["bought"] for r in available); wrong=sum(r["grade"].get("wrong_buy",False) for r in available)
    return {"frozen_n":len(ids),"finished":len(available),"verified":successes if available else None,
            "verified_over_frozen":successes/len(ids) if len(available)==len(ids) else None,
            "bought":bought if available else None,"known_wrong_buys":wrong if available else None,
            "known_wrong_over_bought":wrong/bought if bought else None,
            "purchase_coverage":bought/len(ids) if len(available)==len(ids) else None,
            "feasible_abstentions":sum(r["grade"]["reason"]=="feasible_abstention" for r in available) if available else None,
            "review":sum(r["grade"]["review"] for r in available) if available else None,
            "native_gold":sum(r["grade"]["native_outcome"]=="gold_purchase" for r in available) if available else None,
            "native_alternative":sum(r["grade"]["native_outcome"]=="valid_alternative_purchase" for r in available) if available else None,
            "calls":sum(r["env_calls"] for r in available) if available else None,
            "statuses":dict(Counter(rows[i]["status"] if i in rows else "missing" for i in ids)),
            "outcomes":dict(Counter(r["grade"]["reason"] for r in available))}

def compare(root=REAL):
    m,_,truth=panel(); pid=locked(m)
    arms={arm:read_arm(root,arm,m,truth,pid) for arm in (*RULES,"base")}
    report={"protocol_id":pid,"panels":{},"pairs":{}}
    for scope,ids in [("canary",m["canary"]),("all",m["order"])]:
        report["panels"][scope]={arm:stats(rr,ids) for arm,rr in arms.items()}
        for name in RULES:
            pairs=[];counts=Counter()
            for i in ids:
                rule=arms[name].get(i,{});base=arms["base"].get(i,{})
                if any(r.get("status","missing") in BAD_INFRA or "grade" not in r or r["grade"]["review"] for r in [base,rule]):continue
                x=base["grade"]["verified"]; y=rule["grade"]["verified"]
                outcome="both_pass" if x and y else "base_only" if x else "rule_only" if y else "neither"
                counts[outcome]+=1; pairs.append(i)
            complete_families=[s for s in m["sources"] if len([i for i in pairs if truth[i]["source"]==s])==2]
            report["pairs"][scope+"_"+name]={"frozen":len(ids),"matched_judged":len(pairs),"pending_or_unjudged":len(ids)-len(pairs),
                "discordance":dict(counts) if pairs else None,"base_minus_rule":(counts["base_only"]-counts["rule_only"])/len(pairs) if pairs else None,
                "complete_sources":len(complete_families),"both_siblings_correct":{arm:sum(all(arms[arm][i]["grade"]["verified"]
                for i in pairs if truth[i]["source"]==s) for s in complete_families) for arm in (name,"base")} if complete_families else None}
    root.mkdir(parents=True,exist_ok=True);atomic(root/"comparison.json",report)
    fields=["id","source","cell","transition","arm","status","outcome","verified","env_calls","model_requests","seconds","prompt_tokens","completion_tokens","diagnostic"]
    with (root/"by_task.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fields);w.writeheader()
        for i in m["order"]:
            for arm,rs in arms.items():
                t=truth[i];r=rs.get(i,{});g=r.get("grade",{});tokens=r.get("tokens",{})
                hint=None
                if g and not g["verified"] and r.get("status")=="completed":
                    hint=("review_purchase" if g["review"] else "witness_not_in_results" if not g["witness_seen"] else
                          "witness_not_opened" if not g["witness_opened"] else "witness_sku_not_verified" if not g["witness_sku_verified"] else "decision_after_price_check")
                w.writerow(dict(id=i,source=t["source"],cell=t["cell"],transition=t["transition"],arm=arm,status=r.get("status","NOT_RUN"),
                                outcome=g.get("reason"),verified=g.get("verified"),env_calls=r.get("env_calls"),model_requests=r.get("model_requests"),
                                seconds=r.get("seconds"),prompt_tokens=tokens.get("prompt_tokens"),completion_tokens=tokens.get("completion_tokens"),diagnostic=hint))
    with (root/"base_review_queue.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["id","source","cell","base_outcome","primary_rule_outcome","routing","trace"])
        for i in m["order"]:
            b=arms["base"].get(i); other=arms[RULES[0]].get(i,{})
            if not b or "grade" not in b or b["grade"]["verified"]:continue
            g=b["grade"]; reason=g["reason"]
            routing=("runtime_or_context" if b["status"] in BAD_INFRA else "label_review" if g["review"] else
                     "tool_protocol" if b["status"]!="completed" else "inspect_retrieval" if not g["witness_seen"] else
                     "inspect_candidate_choice" if not g["witness_opened"] else "inspect_sku_evidence" if not g["witness_sku_verified"] else "inspect_purchase_or_stop")
            w.writerow([i,b["source"],b["cell"],reason,other.get("grade",{}).get("reason"),routing,f"base/{i}.trace.json.gz"])
    return report

if __name__=="__main__":
    import json
    print(json.dumps(compare()["panels"],ensure_ascii=False,indent=2))

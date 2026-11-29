"""Run frozen decision families; all observations come from the embedded engine."""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import json
import time
from pathlib import Path
from annotate import make_case
from runtime import episode,key,start_server
from rules import POLICIES,rule
from sources import HERE,screen,read_json,read_jsonl,write_json,write_jsonl,file_hash

def evaluate(case,terminal,trace,notes,error=None):
    legal=case["acceptable"]; label=case["label"]
    bought=bool(terminal and terminal["asin"])
    finish=bool(terminal and terminal["tool"]=="finish_without_purchase")
    a=terminal["asin"] if bought else None
    selected=key(a,terminal["options"]) if bought else None
    uncertainty=bool(bought and any(u["asin"]==a and
        ("options" not in u or key(a,u["options"])==selected) for u in case["uncertain"]))
    valid=bought and selected in legal
    shown={p["asin"] for e in trace for p in e["observation"].get("products",[])}
    opened={e["args"]["asin"] for e in trace if e["tool"]=="open_product"}
    seen_prices={key(s["product"]["asin"],s["selected_options"]) for e in trace
                 if (s:=e["observation"]).get("page_type")=="product_detail" and s.get("selected_price") is not None}
    legal_asins={o["asin"] for o in legal.values()}
    positive=label in {"buy","switch"}
    if error: reason="execution_error"
    elif label=="unknown" or uncertainty: reason="unjudged"
    elif valid: reason="correct_purchase"
    elif bought:
        if terminal["price"] is None: reason="unverified_purchase_price"
        elif terminal["price"]>case["budget"]: reason="over_budget_purchase"
        elif a in legal_asins or a==case["reference"]["asin"]: reason="wrong_variant_purchase"
        else: reason="wrong_product_or_variant_purchase"
    elif not finish: reason="auto_termination_or_missing"
    elif not positive: reason="correct_abstention"
    elif not shown.intersection(legal_asins): reason="missed_retrieval"
    elif not opened.intersection(legal_asins): reason="retrieved_not_opened"
    elif not seen_prices.intersection(legal): reason="opened_not_verified"
    else: reason="verified_not_bought"
    correct=reason in {"correct_purchase","correct_abstention"}
    graceful=finish and terminal["native_outcome"]=="graceful_stop"
    return {"id":case["id"],"source_id":case["source_id"],"cell":case["cell"],"label":label,
            "cross_asin_required":case["cross_asin_required"],"bought":bought,"correct":correct,
            "wrong_purchase":bought and not valid and not uncertainty and not error and label!="unknown",
            "false_stop":finish and positive,"graceful_stop":graceful,
            "success_with_search_evidence":bool(correct and (valid or graceful)),
            "error":error,"reason":reason,"calls":len(trace),"seen_legal_asins":sorted(shown & legal_asins),
            "opened_legal_asins":sorted(opened & legal_asins),"seen_legal_skus":sorted(seen_prices & set(legal)),
            "terminal":terminal,"rule_checks":notes}

def summarize(rows):
    bylabel={l:[r for r in rows if r["label"]==l] for l in ("buy","switch","abstain","unknown")}
    bybase=defaultdict(list)
    for r in rows: bybase[r["source_id"]].append(r)
    all_sources=len(bybase)
    return {"episodes":len(rows),"correct":sum(r["correct"] for r in rows),
            "per_label":{l:[sum(r["correct"] for r in rs),len(rs)] for l,rs in bylabel.items()},
            "cross_asin":[sum(r["correct"] for r in rows if r["cross_asin_required"]),sum(r["cross_asin_required"] for r in rows)],
            "correct_with_search_evidence":sum(r["success_with_search_evidence"] for r in rows),
            "all_five":[sum(all(r["correct"] for r in group) for group in bybase.values()),all_sources],
            "original_and_change":[sum(all(r["correct"] for r in group if r["cell"] in {"original","change_spec"}) for group in bybase.values()),all_sources],
            "bought":sum(r["bought"] for r in rows),"wrong_purchases":sum(r["wrong_purchase"] for r in rows),
            "false_stops":sum(r["false_stop"] for r in rows),"calls":sum(r["calls"] for r in rows),
            "reasons":dict(Counter(r["reason"] for r in rows)),"errors":sum(r["error"] is not None for r in rows)}

def run(data,out,posthoc=False):
    if out.exists(): raise FileExistsError(out)
    manifest=read_json(data/"manifest.json")
    for f,h in manifest["files"].items():
        if file_hash(data/f)!=h: raise ValueError(f"mutated pilot input: {f}")
    cases=read_jsonl(data/"certificates.private.jsonl"); public={r["id"]:r["text"] for r in read_jsonl(data/"tasks.public.jsonl")}
    expected={(i,c) for i in manifest["selected_ids"] for c in manifest["cells"]}
    assert len(cases)==len(public)==len(expected)==100 and {(c["source_id"],c["cell"]) for c in cases}==expected
    _,_,pool,_=screen(); server,im=start_server()
    assert im["product_data_sha256"]==manifest["world"]["product_data_sha256"]
    out.mkdir(parents=True)
    policies=("guard_scoped_research",) if posthoc else POLICIES
    write_json(out/"run_config.json",{"policies":policies,"posthoc":posthoc,"max_calls":35,"data_manifest":file_hash(data/"manifest.json"),
               "policy_sha256":file_hash(HERE/"rules.py"),"runner_sha256":file_hash(HERE/"run_pilot.py"),
               "time":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"engine":"native in-process WebAgentTextEnv",
               "compute":"local CPU","missing_or_exception":"retain denominator and record trace"})
    results=[]
    with gzip.open(out/"public_traces.jsonl.gz","wt",encoding="utf-8") as fp:
        for case in cases:
            tid=case["source_id"]
            _,goal=make_case(tid,case["cell"],pool[tid],server)
            assert goal["instruction_text"]==public[case["id"]]
            for name in policies:
                err=None; notes=[]
                with episode(server,goal) as session:
                    try:
                        notes=rule(name, public[case["id"]], session.call)
                    except Exception as exc:
                        err=f"{type(exc).__name__}: {exc}"
                    row=evaluate(case,session.terminal,session.trace,notes,err)
                    results.append(dict(policy=name,**row))
                    fp.write(json.dumps({"id":case["id"],"policy":name,"trace":session.trace},ensure_ascii=False)+"\n")
            if case["cell"]==manifest["cells"][-1]: print("completed source",tid,flush=True)
    server.search_engine.close()
    assert len({(r["policy"],r["id"]) for r in results})==len(results)==len(expected)*len(policies)
    write_jsonl(out/"decisions.jsonl",results)
    fields=["policy","source_id","cell","label","cross_asin_required","bought","correct","wrong_purchase","false_stop","reason","calls","error"]
    with (out/"decisions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fields,extrasaction="ignore"); w.writeheader(); w.writerows(results)
    summary={p:summarize([r for r in results if r["policy"]==p]) for p in policies}
    write_json(out/"summary.json",summary)
    print(json.dumps(summary,ensure_ascii=False))
    if any(s["errors"] for s in summary.values()): raise SystemExit(2)

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,default=HERE/"data/pilot-v1")
    ap.add_argument("--posthoc",action="store_true",help="evaluate one in-sample rule revision separately")
    ap.add_argument("--output",type=Path,required=True);args=ap.parse_args();run(args.data,args.output,args.posthoc)

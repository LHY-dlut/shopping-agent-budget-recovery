"""Replay train-only demonstrations against the native shop and record public model inputs."""
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP/"base_rule_pairs"), str(EXP/"buy_switch_abstain_cpu")]
from cohort import SOURCE, MANIFEST, DATA as DEV_PANEL, REPO, read_json, read_jsonl, file_hash
from runtime import start_server, episode
from agents import PROMPT, TOOLS, execute, public_page
from web_agent_site.engine.constraints import explicit_budget_from_instruction

SEED = 20261120
CACHE = HERE/".cache"

def order(tid):
    return hashlib.sha256(f"{SEED}:{tid}".encode()).hexdigest()

def replay(server, row):
    tid = row["task_id"]
    goal = server.goals[tid]
    text = next(m["content"] for m in row["messages"] if m["role"] == "user").removeprefix("Instruction: ").strip()
    if goal["instruction_text"].strip() != text:
        raise ValueError("instruction/goal mismatch")
    cap = explicit_budget_from_instruction(text)
    actions = []
    messages = [{"role":"system","content":PROMPT}]
    returned = closed = avoided = False
    with episode(server,goal) as s:
        messages.append({"role":"user","content":text+"\n"+public_page(s.obs)})
        for msg in row["messages"]:
            if msg["role"]!="assistant": continue
            tc=msg.get("tool_calls") or []
            if len(tc)!=1: raise ValueError("teacher did not select exactly one tool")
            fn=tc[0]["function"]; name=fn["name"]
            args=fn["arguments"]
            args=json.loads(args) if isinstance(args,str) else args
            if name=="think": raise ValueError("non-public think step")
            before=s.obs; price=before.get("selected_price")
            complete=bool(before.get("selected_options")) and set(before["selected_options"])==set(before.get("available_options",{}))
            if complete and cap is not None and price is not None and price>cap and name!="buy_now":
                avoided=True
            if name=="buy_now" and actions and actions[-1]=="select_option" and complete and price is not None and (cap is None or price<=cap):
                closed=True
            state=execute(s,name,args)
            if before["page_type"]=="information_subpage" and name=="prev_page" and state["page_type"]=="product_detail":
                returned=True
            call_id=f"call_{len(actions)+1}"
            call={"id":call_id,"type":"function","function":{"name":name,"arguments":json.dumps(args,ensure_ascii=False,separators=(",",":"))}}
            messages.extend([{"role":"assistant","content":None,"tool_calls":[call]},
                             {"role":"tool","tool_call_id":call_id,"name":name,"content":public_page(state)}])
            actions.append(name)
        if not s.terminal or s.terminal["native_outcome"]!="gold_purchase":
            raise ValueError("teacher replay did not end in a verified gold purchase")
    return {"task_id":tid,"trajectory_id":f"train-replay-{tid}","messages":messages,"tools":TOOLS}, {
        "task_id":tid,"actions":len(actions),"return_to_detail":returned,"direct_verified_buy":closed,
        "continued_after_overbudget":avoided,"category":goal["category"],"asin":goal["asin"]}

def main():
    CACHE.mkdir(exist_ok=True)
    manifest=read_json(MANIFEST)
    train={i for b in manifest["buckets"].values() for i in b["train_task_ids"]}
    dev={i for b in manifest["buckets"].values() for i in b["validation_task_ids"]}
    final={r["task_id"] for r in read_jsonl(REPO/"data/evaluation/tasks.jsonl")}
    monitor={r["task_id"] for r in read_jsonl(REPO/"data/grpo/validation.jsonl")}
    prior=set(read_json(EXP/"buy_switch_abstain_cpu/data/pilot-v1/manifest.json")["selected_ids"])
    prior.update(read_json(EXP/"ask_or_act_cpu/selection_review.json")["source_task_ids"])
    protected=train-(dev|final|monitor|prior|set(read_json(DEV_PANEL/"manifest.json")["sources"]))
    profile=REPO/"outputs/handoff/stage-b/tokenizer-20261029T152138Z/token_per_task.jsonl"
    lengths={r["task_id"]:r["total_tokens"] for r in read_jsonl(profile)}
    rows={r["task_id"]:r for r in read_jsonl(SOURCE) if r["task_id"] in protected}
    # Use ordinary consumer inventory and an independently seeded order. Scores
    # on the development tasks never enter selection.
    server,_=start_server()
    rejected=Counter(); selected=[]; per_leaf=Counter()
    try:
        for tid in sorted(rows,key=order):
            goal=server.goals[tid]; category=goal["category"]
            if lengths[tid]>8192 or per_leaf[category]>=5: continue
            if any(v in category for v in ("刀剑","武器","弩","枪","化学","危险","农药","药品","医疗","药房","易燃","成人用品","打火机")): continue
            try: data,facts=replay(server,rows[tid])
            except (ValueError,KeyError,RuntimeError) as e:
                rejected[str(e)[:100]]+=1; continue
            selected.append({"data":data,"facts":facts});per_leaf[category]+=1
            if len(selected)%50==0:print("replayed",len(selected),flush=True)
            if len(selected)==200:break
    finally:server.search_engine.close()
    with gzip.open(CACHE/"replays.jsonl.gz","wt",encoding="utf-8") as f:
        for r in selected:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    meta={"source_sha256":file_hash(SOURCE),"curriculum_sha256":file_hash(MANIFEST),"seed":SEED,
          "replayed":len(selected),"rejection_reasons":dict(rejected),"forbidden_overlap":sorted({r["facts"]["task_id"] for r in selected}&(dev|final|monitor|prior))}
    (CACHE/"replay-audit.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(meta,flush=True)

if __name__=="__main__": main()

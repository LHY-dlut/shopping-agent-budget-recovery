"""Audit the complete-history next decisions of train pairs over the GPU-tested window."""
import gzip
import json
from freeze_data import HERE, LIMIT, TextProcessor, inspect_supervised_example, lines, read, dump


def main():
    m=read(HERE/"data/manifest.json")
    excluded=set(m["both_arms_excluded_overlength"])
    proofs={r["pair"]:r for r in lines(HERE/"native/witnesses.private.jsonl")}
    proc=TextProcessor();audit=[]
    with gzip.open(HERE/"native/training-candidates.jsonl.gz","rt",encoding="utf-8") as f:
        for r in map(json.loads,f):
            if r["id"] not in excluded:continue
            fork=proofs[r["id"]]["switch"]["fork_after"]
            samples={}
            for name in ("positive","repair","control"):
                messages=r[name]["messages"][:2+2*fork+1]
                if messages[-1]["role"]!="assistant" or len(messages[-1]["tool_calls"])!=1:raise ValueError("unexpected fork action")
                action=messages[-1]["tool_calls"][0]["function"]["name"]
                expected=proofs[r["id"]]["within" if name=="positive" else "switch"]["actions"][fork][0]
                if action!=expected:raise ValueError("missing verified decision at fork")
                s=inspect_supervised_example(messages,r[name]["tools"],proc,LIMIT,proc)
                if s["status"]!="KEPT":raise ValueError(f"fork does not fit: {r['id']} {name}")
                samples[name]={"next_action":action,"input_tokens":s["total_tokens"],"supervised_tokens":s["supervised_tokens"]}
            audit.append({"case":r["id"],"prefix_steps":fork,"message_count":2+2*fork+1,"samples":samples})
    if {r["case"] for r in audit}!=excluded:raise ValueError("prefix audit incomplete")
    dump(HERE/"audit/fork-only-reserve.json",{"included_in_primary_training":False,"cut":"from native home through the next assistant action at the fork",
                                            "rows":audit})
    print("reserved matched decision prefixes",len(audit),"of",len(excluded))

if __name__=="__main__":main()

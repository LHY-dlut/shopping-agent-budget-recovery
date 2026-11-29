"""Find two distinct, teacher-witnessed offers from unused SFT train sources."""
from collections import Counter, defaultdict
from pathlib import Path
import re
from screen import (HERE, EXP, REPO, MANIFEST, SOURCE, PRIOR, PREVIOUS, candidates, read_json,
                    read_jsonl, original_actions, priced_offers, start_server, episode, execute,
                    key, write_json, write_jsonl)


def fresh_train():
    split=read_json(MANIFEST)["buckets"].values()
    allowed={i for b in split for i in b["train_task_ids"]}
    blocked={i for b in split for i in b["validation_task_ids"]}
    blocked.update(read_json(PRIOR/"manifest.json")["selected_ids"])
    blocked.update(read_json(EXP/"ask_or_act_cpu/selection_review.json")["source_task_ids"])
    blocked.update(read_json(EXP/"base_rule_pairs/data/manifest.json")["sources"])
    blocked.update(read_json(PREVIOUS/"data/manifest.json")["common_sources"])
    for file in ("data/evaluation/tasks.jsonl","data/grpo/validation.jsonl"):
        blocked.update(r["task_id"] for r in read_jsonl(REPO/file))
    return allowed-blocked


def witness(server,row):
    tid=row["task_id"]
    with episode(server,server.goals[tid]) as shopper:
        for name,args in original_actions(row):
            execute(shopper,name,args)
        t=shopper.terminal
        evidence=server.user_sessions[shopper.env.session].get("verbose_info") or {}
        if not t or t["native_outcome"]!="gold_purchase" or evidence.get("reward_valid") is not True:
            return None
    p=server.product_item_dict[t["asin"]]
    prices=[o for o in priced_offers(p) if key(o["asin"],o["options"])==key(t["asin"],t["options"])]
    if len(prices)!=1 or prices[0]["price"]!=t["price"] or not t["options"]:return None
    return dict(source=tid,asin=t["asin"],category=p["category"],title=p["title"],
                options=t["options"],price=t["price"],native="gold_purchase",reward_valid=True)


def main():
    out=HERE/"audit/proposals.jsonl"
    if out.exists():raise FileExistsError(out)
    anchors=set(candidates())
    screened={r["source"]:r for r in read_jsonl(HERE/"audit/screen.jsonl") if r["status"]=="screened"}
    allowed=fresh_train()
    teachers={r["task_id"]:r for r in read_jsonl(SOURCE) if r["task_id"] in allowed}
    server,index=start_server()
    cache={}; pairs={}; counts=Counter()
    try:
        by_asin={str(server.goals[i]["asin"]):i for i in teachers}
        for tid in sorted(anchors & screened.keys()):
            row=screened[tid]; category=row["category"]
            qs=dict.fromkeys((row["query"],category.split("›")[-1],row["query"].split()[0]))
            for query in qs:
                if len(query.strip())<2 or re.search(r"\d{8,}|[「」\r\n]",query):continue
                with episode(server,server.goals[tid]) as shopper:
                    page=execute(shopper,"search_products",{"query":query})
                asins=[p["asin"] for p in page["products"]]
                if row["reference"]["asin"] not in asins: continue
                for asin in asins:
                    donor=by_asin.get(asin)
                    if donor is None or donor==tid or server.goals[donor]["category"]!=category:continue
                    source_key=tuple(sorted((tid,donor)))
                    if source_key in pairs:continue
                    for i in source_key:
                        if i not in cache:cache[i]=witness(server,teachers[i])
                    offers=[cache[i] for i in source_key]
                    if None in offers:counts["uncertified_offer"]+=1;continue
                    first,second=sorted(offers,key=lambda o:-o["price"])
                    # Reject extreme price differences typical of parts, deposits and unrelated articles.
                    if first["price"]-second["price"]<1 or not 1.06<=first["price"]/second["price"]<=5:
                        counts["price_gap"]+=1;continue
                    if first["title"]==second["title"] or not all(any(p["asin"]==o["asin"] and p["title"] for p in page["products"]) for o in offers):continue
                    pairs[source_key]={"id":"-".join(map(str,source_key)),"anchor":tid,"category":category,"query":query,
                                       "preferred":first,"fallback":second}
    finally:server.search_engine.close()
    write_jsonl(out,[pairs[k] for k in sorted(pairs)])
    write_json(HERE/"audit/proposal-summary.json",{"anchors":len(anchors),"pairs":len(pairs),
               "independent_original_teacher_replays":len(cache),"native_index":index["index_sha256"],"filter_counts_by_encounter":counts})
    print("pairs for semantic review:",len(pairs),"teacher source replays:",len(cache))

if __name__=="__main__":main()

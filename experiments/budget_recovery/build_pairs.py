"""Build catalog-grounded two-option briefs and execute their counterfactual continuations."""
from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
import gzip
import json
from pathlib import Path
import tempfile

from screen import HERE, read_json, read_jsonl, write_json, file_hash, start_server, episode, execute, key
from recovery_protocol import brief, caps, demonstrate, signature, select, switch_to_other

# Public titles and actual selected options were inspected together. Pairs such
# as a fork-lift decal / dipstick or a case / memory-card adapter were excluded.
CROSS = set("""
1610-14041 1952-15984 2498-15287 3142-10882 3361-18186 3434-11341
3724-9797 4006-6262 6621-16979 6674-16057 6960-10706 8504-10531
8720-15070 15733-16233 16362-19229 16749-23096 17121-18928 17868-21247
17920-20899 18498-19787
""".split())
# These alternative options are distinct acceptable purchases only under the
# newly authored brief. The source user's original SKU request is kept intact.
SAME = set(map(int,"""
1537 2028 2191 3277 4217 5772 6252 6487 8250 8445 8524 8783 8807 9262 9402
9516 10495 11111 11177 11743 11763 11931 12886 14646 14790 14939 15247 15359
15988 16149 16501 16552 16911 17259 18441 18631 19001 19601 19837 20148 21179
21942 22154 22386 22396 22890
""".split()))


def same_offer(row,server):
    ref=row["reference"]
    def comparable(o):
        ratio=max(o["price"],ref["price"])/min(o["price"],ref["price"])
        a,b=o["options"],ref["options"]
        return (o["asin"]==ref["asin"] and set(a)==set(b) and sum(a[k].casefold()!=b[k].casefold() for k in a)==1
                and abs(o["price"]-ref["price"])>=1 and 1.06<=ratio<=4)
    options=[o for o in row["alternatives"] if comparable(o)]
    if not options:raise ValueError(f"reviewed SKU no longer available for {row['source']}")
    def similarity(o):
        text=lambda d:" ".join(d.values()).casefold()
        return (SequenceMatcher(None,text(ref["options"]),text(o["options"])).ratio(),
                -abs(o["price"]-ref["price"]),tuple(o["options"].values()))
    other=max(options,key=similarity)
    common={"source":row["source"],"title":server.product_item_dict[ref["asin"]]["title"]}
    return [dict(common,**{k:o[k] for k in ("asin","options","price")}) for o in (ref,other)]


def cases(server):
    proposals=read_jsonl(HERE/"audit/proposals.jsonl")
    targets=read_jsonl(HERE/"audit/screen.jsonl")
    if not CROSS<={p["id"] for p in proposals} or not SAME<={p["source"] for p in targets}:
        raise ValueError("reviewed source missing")
    raw=[(p["id"],p["anchor"],"cross_product",p["query"],[p["preferred"],p["fallback"]]) for p in proposals if p["id"] in CROSS]
    raw += [(str(p["source"]),p["source"],"within_product",p["query"],same_offer(p,server)) for p in targets if p["source"] in SAME]
    final=[]
    sources,asins=set(),set()
    for uid,anchor,route,query,offers in raw:
        group={o["source"] for o in offers}
        products={o["asin"] for o in offers}
        if group & sources or products & asins:raise ValueError(f"reviewed pairs share source or intended product: {uid}")
        sources.update(group);asins.update(products)
        expensive,cheap=sorted(deepcopy(offers),key=lambda o:-o["price"])
        with episode(server,server.goals[anchor]) as shopper:
            page=execute(shopper,"search_products",{"query":query})
        for offer in (expensive,cheap):
            title=offer["title"].strip()
            snippet=next((title[:n] for n in range(min(16,len(title)),len(title)+1)
                          if [v["asin"] for v in page["products"] if title[:n] in v["title"]]==[offer["asin"]]),None)
            if not snippet or any(ch in query+snippet+"".join(offer["options"].values()) for ch in "「」\r\n"):
                raise ValueError(f"unrepresentable public offer: {uid}")
            offer["snippet"]=snippet
        display=[expensive,cheap]
        if int(signature(["option-position",uid]),16)%2:display.reverse()
        final.append({"id":uid,"source":anchor,"sources":sorted(group),"route":route,"query":query,"expensive":expensive,
                      "cheap":cheap,"display":display,"caps":caps(expensive["price"],cheap["price"])})
    for route in ("cross_product","within_product"):
        subset=sorted((p for p in final if p["route"]==route),key=lambda p:signature(["budget-split-v1",p["id"]]))
        heldout={p["id"] for p in subset[:max(1,round(len(subset)/3))]}
        for p in subset:p["split"]="pilot_dev" if p["id"] in heldout else "pilot_train"
    return final


def one_original_pair(server):
    # Re-run both branches of the one native annotation match without granting
    # a new SKU preference. The original request's price phrase alone changes.
    audit=read_json(HERE/"audit/natural-catalog.json")["candidates"]
    if list(audit)!=["6549"] or len(audit["6549"])!=1:raise ValueError("original natural screen changed")
    row=next(x for x in read_jsonl(HERE/"audit/screen.jsonl") if x["source"]==6549)
    alt=audit["6549"][0]; ref=row["reference"]
    old="价格在10-15元"
    if row["instruction"].count(old)!=1:raise ValueError("original budget phrase ambiguous")
    out=[]
    for high,limit in [(True,60),(False,30)]:
        text=row["instruction"].replace(old,f"预算不超过{limit}元")
        goal=dict(server.goals[6549],instruction_text=text,price_upper=limit)
        with episode(server,goal) as s:
            execute(s,"search_products",{"query":row["query"]})
            execute(s,"open_product",{"asin":alt["asin"]});select(s,alt)
            fork=signature(s.obs)
            if not high:switch_to_other(s,{"cheap":ref})
            execute(s,"buy_now",{})
            native=server.user_sessions[s.env.session]["verbose_info"]
            if not native["reward_valid"] or native["reward_type"]!=("valid_alternative_purchase" if high else "gold_purchase"):
                raise ValueError("original-scope witness did not pass its original reward contract")
            out.append({"text":text,"fork_hash":fork,"actions":[[t["tool"],t["args"]] for t in s.trace],
                        "terminal":s.terminal,"reward_valid":True})
    if out[0]["fork_hash"]!=out[1]["fork_hash"]:raise ValueError("natural fork not matched")
    return out


def dump_lines(path,rows):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")


def main():
    final=HERE/"native"
    if final.exists():raise FileExistsError(final)
    server,index=start_server()
    try:
        cohort=cases(server)
        original=one_original_pair(server)
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            dest=Path(temp)/"native";dest.mkdir()
            docs,proofs=[],[]
            for c in cohort:
                high=brief(c,"within");low=brief(c,"switch")
                positive,within=demonstrate(server,c,high,"within")
                repair,switch=demonstrate(server,c,low,"switch")
                control,ordinary=demonstrate(server,c,high,"switch")
                _,none=demonstrate(server,c,brief(c,"neither"),"neither")
                # The treatment differs only in the cap shown in the first
                # user message on the recovery demonstration.
                if repair["messages"][2:]!=control["messages"][2:] or switch["actions"]!=ordinary["actions"]:
                    raise ValueError(f"mismatched paired trajectories: {c['id']}")
                if len({w["fork_hash"] for w in (within,switch,ordinary,none)})!=1:
                    raise ValueError(f"checkout changed across cells: {c['id']}")
                proofs.append(dict(pair=c["id"],within=within,switch=switch,neither=none,control_switch=ordinary))
                if c["split"]=="pilot_train":
                    docs.append({"id":c["id"],"source":c["source"],"positive":positive,"repair":repair,"control":control})
            dump_lines(dest/"cases.private.jsonl",cohort)
            dump_lines(dest/"witnesses.private.jsonl",proofs)
            with gzip.open(dest/"training-candidates.jsonl.gz","wt",encoding="utf-8",newline="\n") as f:
                for row in docs:f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
            write_json(dest/"original-scope-witnesses.json",original)
            write_json(dest/"summary.json",{"cases":len(cohort),"splits":dict(Counter(c["split"] for c in cohort)),
                       "routes":dict(Counter(c["route"] for c in cohort)),"index_sha256":index["index_sha256"],
                       "natural_sources":1,"derived_replays":len(cohort)*4,
                       "none_native":dict(Counter(x["neither"]["score"]["native"] for x in proofs)),
                       "files":{p.name:file_hash(p) for p in dest.iterdir()}})
            dest.rename(final)
    finally:server.search_engine.close()
    print(read_json(final/"summary.json")["splits"],"sources in native experimental groups")

if __name__=="__main__":main()

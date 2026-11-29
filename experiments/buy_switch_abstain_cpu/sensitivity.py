"""Shadow audit: how much does a negative certificate depend on v3 text matching?"""
from collections import Counter
from pathlib import Path
from annotate import inventory,spec_verdict
from review import EDITS
from sources import HERE,read_jsonl,write_jsonl
from prepare_local import PRODUCTS
from web_agent_site.engine.comparators import compare_category
import json

def audit(data,output):
    # Use the entire catalog and retain the native category gate. Relax all
    # brand/model/function requirements to flag plausible false negatives.
    with PRODUCTS.open(encoding="utf-8") as f: catalog=json.load(f)
    cases=read_jsonl(data/"certificates.private.jsonl")
    groups={}; stocks={}; results=[]
    for case in cases:
        if case["label"]!="abstain": continue
        cat=case["category"]
        if cat not in groups: groups[cat]=[p for p in catalog if compare_category(cat,p)["status"]!="fail"]
        counts=Counter(); examples={}
        for p in groups[cat]:
            asin=p["asin"]
            if asin not in stocks: stocks[asin]=inventory(p)
            offers,warnings=stocks[asin]
            if warnings:
                counts["unknown_inventory_products"]+=1
            for offer in offers:
                if offer["price"] is not None and offer["price"]>case["budget"]: continue
                verdict=spec_verdict(offer["options"],EDITS[case["source_id"]],case["changed"])
                if verdict=="fail": continue
                kind="affordable_slot_match" if verdict=="pass" and offer["price"] is not None and offer["availability_known"] else "unknown_slot_stock_or_price"
                counts[kind]+=1
                if kind not in examples:
                    examples[kind]={"asin":asin,"title":p["title"],"options":offer["options"],"price":offer["price"]}
        results.append({"id":case["id"],"category_products":len(groups[cat]),"counts":dict(counts),"examples":examples,
                        "relaxed_verdict":"NEEDS_SEMANTIC_REVIEW" if any(counts.values()) else "EMPTY_EVEN_AFTER_RELAXATION"})
    write_jsonl(output,results)
    print(Counter(r["relaxed_verdict"] for r in results))

if __name__=="__main__":
    audit(HERE/"data/pilot-v1",HERE/"checks/negative-sensitivity.jsonl")

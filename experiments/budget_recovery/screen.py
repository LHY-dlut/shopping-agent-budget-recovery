"""Find complete, purchasable SKU alternatives in the teacher's publicly reachable results."""
import argparse
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "base_rule_pairs"))
from cohort import REPO, CATALOG, SOURCE, MANIFEST, read_json, read_jsonl, file_hash
from runtime import start_server, episode, key
from sources import screen
from annotate import inventory
from agents import execute
from common import write_json, write_jsonl
from web_agent_site.engine.reward import evaluate_purchase

PREVIOUS = EXP / "continuous_sft"
EVIDENCE = PREVIOUS / "checks/a98-20261120-1935"
SELECTION = EVIDENCE / "next-candidate-screen.json"
PRIOR = EXP / "buy_switch_abstain_cpu/data/pilot-v1"
SUCCESS = {"gold_purchase", "valid_alternative_purchase"}


def candidates():
    frozen = read_json(SELECTION)
    ids = frozen["ids"]
    old = read_json(PRIOR/"manifest.json")
    split = read_json(MANIFEST)["buckets"].values()
    train = {i for b in split for i in b["train_task_ids"]}
    forbidden = {i for b in split for i in b["validation_task_ids"]}
    for path in (REPO/"data/evaluation/tasks.jsonl", REPO/"data/grpo/validation.jsonl"):
        forbidden.update(r["task_id"] for r in read_jsonl(path))
    forbidden.update(old["selected_ids"])
    forbidden.update(read_json(EXP/"ask_or_act_cpu/selection_review.json")["source_task_ids"])
    forbidden.update(read_json(EXP/"base_rule_pairs/data/manifest.json")["sources"])
    forbidden.update(read_json(PREVIOUS/"data/manifest.json")["common_sources"])
    expected = (set(old["candidate_ids"]) & train) - forbidden
    if len(ids) != len(set(ids)) or set(ids) != expected or frozen["fresh_sources"] != len(ids):
        raise ValueError("the prior candidate screen no longer matches the source splits")
    return ids


def original_actions(row):
    result = []
    for m in row["messages"]:
        if m["role"] != "assistant":
            continue
        for t in m.get("tool_calls", []):
            f = t["function"]
            if f["name"] != "think":
                import json
                result.append((f["name"], json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]))
    return result


def priced_offers(product):
    offers, warnings = inventory(product)
    if warnings:
        return []
    return [o for o in offers if o["availability_known"] and o["price"] is not None and o["price"] > 0
            and Decimal(str(o["price"])).as_tuple().exponent >= -2]


def screen_source(server, tid, item, row, stock):
    goal = server.goals[tid]
    actions = original_actions(row)
    text = item["instruction"]
    if goal["instruction_text"].strip() != text:
        raise ValueError("goal mismatch")
    with episode(server, goal) as shopper:
        for tool, args in actions:
            execute(shopper, tool, args)
        terminal = shopper.terminal
        if not terminal or terminal["native_outcome"] != "gold_purchase":
            return {"source":tid, "status":"teacher_not_gold"}
    ref = str(terminal["asin"])
    ref_key = key(ref,terminal["options"])
    queries = dict.fromkeys(args["query"] for tool,args in actions if tool=="search_products")
    queries = [q for q in queries if len(q.strip())>=2 and not re.search(r"\d{8,}",q) and q != item["product"]["title"]]
    pages = []
    for q in queries:
        with episode(server, goal) as shopper:
            page = execute(shopper, "search_products", {"query":q})
        visible = [str(x["asin"]) for x in page["products"]]
        if ref in visible:
            pages.append((q,visible))
    if not pages:
        return {"source":tid,"status":"reference_not_on_first_query_page"}
    category = goal["category"]
    best = None
    for query,visible in pages:
        options = []
        for asin in visible:
            prod = server.product_item_dict[asin]
            if prod["category"] != category:
                continue
            if asin not in stock:
                stock[asin] = priced_offers(prod)
            for offer in stock[asin]:
                if key(asin,offer["options"]) == ref_key or offer["price"] == terminal["price"]:
                    continue
                r = evaluate_purchase(prod,dict(goal,price_upper=None),selected_options=offer["options"])
                # Each accepted natural option satisfies all scored non-price requirements.
                options.append({"asin":asin,"options":offer["options"],"price":offer["price"],
                                "natural":r.reward_valid and r.reward_type in SUCCESS})
        ranks = (sum(o["natural"] and o["asin"]!=ref for o in options),
                 sum(o["natural"] for o in options),sum(o["asin"]!=ref for o in options),-len(query))
        if best is None or ranks > best[0]:
            best = ranks, query, options
    target_offers = stock[ref]
    if not any(key(ref,o["options"])==ref_key and o["price"]==terminal["price"] for o in target_offers):
        return {"source":tid,"status":"reference_stock_unverified"}
    return {"source":tid,"status":"screened","instruction":text,"query":best[1],"category":category,
            "reference":{"asin":ref,"options":terminal["options"],"price":terminal["price"]},
            "alternatives":best[2],"original_cap":item["budget"]}


def main(out):
    if out.exists():
        raise FileExistsError(out)
    ids = candidates()
    catalog, rows, pool, _ = screen()
    del catalog
    server, index = start_server()
    try:
        stock = {}
        records = [screen_source(server,tid,pool[tid],rows[tid],stock) for tid in ids]
    finally:
        server.search_engine.close()
    out.mkdir(parents=True)
    write_jsonl(out/"screen.jsonl",records)
    natural = [r for r in records if any(o["natural"] for o in r.get("alternatives",[]))]
    cross = [r["source"] for r in natural if any(o["natural"] and o["asin"]!=r["reference"]["asin"] for o in r["alternatives"])]
    summary = {"screened_sources":len(ids),"states":dict(Counter(r["status"] for r in records)),
               "query_scope":"first page of each teacher search that also contains the reference, exact leaf category",
               "natural_candidate_sources":[r["source"] for r in natural],"natural_cross_product_candidate_sources":cross,
               "inputs":{str(p.relative_to(EXP.parent)):file_hash(p) for p in (SELECTION,CATALOG,SOURCE,MANIFEST)},
               "search_index_sha256":index["index_sha256"],"records_sha256":file_hash(out/"screen.jsonl")}
    write_json(out/"summary.json",summary)
    print(summary["states"],"natural",len(natural),"cross product",len(cross),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE/"audit")
    main(p.parse_args().output)

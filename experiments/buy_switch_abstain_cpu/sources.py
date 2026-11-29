"""Reproduce the pre-existing 150-source screen, before observing policy outcomes."""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
REPO = WORKSPACE / "upstream"
ENV = REPO / "environments/ShopSimulator/shop_env"
sys.path.insert(0, str(HERE.parent / "ask_or_act_cpu"))
from build import eligible
from common import file_hash, read_json, read_jsonl, write_json, write_jsonl
from web_agent_site.engine.constraints import explicit_budget_from_instruction

CATALOG = ENV / "data/fine_items_eval_train_all.json.gz"
SOURCE = REPO / "data/sft_pure_v4/all.jsonl"
MANIFEST = REPO / "data/sft_curriculum/manifest.json"

def screen():
    buckets = read_json(MANIFEST)["buckets"].values()
    train = {i for b in buckets for i in b["train_task_ids"]}
    dev = {i for b in buckets for i in b["validation_task_ids"]}
    final = {r["task_id"] for r in read_jsonl(REPO / "data/evaluation/tasks.jsonl")}
    assert train.isdisjoint(dev | final)
    with gzip.open(CATALOG, "rt", encoding="utf-8") as f:
        catalog = json.load(f)
    rows = {r["task_id"]: r for r in read_jsonl(SOURCE) if r["task_id"] in train}
    assert set(rows) == train
    pool = {}
    counts = dict(train=len(train), budget=0, eligible=0, both=0, crossing=0)
    for tid in sorted(train):
        p = catalog[tid]
        text = next(m["content"] for m in rows[tid]["messages"] if m["role"]=="user").removeprefix("Instruction: ").strip()
        ins = next(i for i in p["instructions"] if i["instruction"].strip()==text)
        budget = explicit_budget_from_instruction(text)
        counts["budget"] += budget is not None
        try:
            _, variants = eligible(p)
        except ValueError:
            continue
        counts["eligible"] += 1
        if budget is None:
            continue
        counts["both"] += 1
        prices = [v["price"] for v in variants]
        if min(prices) <= budget < max(prices):
            pool[tid] = dict(instruction=text, record=ins, budget=budget, offers=variants, product=p)
    counts["crossing"] = len(pool)
    if tuple(counts.values()) != (1073,670,351,233,150):
        raise ValueError(f"Source screen changed: {counts}")
    return catalog, rows, pool, counts

if __name__ == "__main__":
    _, _, pool, counts = screen()
    print(counts)
    for tid, v in pool.items():
        print(tid, v["product"]["category"], v["instruction"])

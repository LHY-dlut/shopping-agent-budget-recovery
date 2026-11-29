"""Scope and freeze the witnessed positive-purchase panel before running either arm."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import gzip
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent / "buy_switch_abstain_cpu"
sys.path.insert(0, str(PILOT))
from sources import REPO, CATALOG, SOURCE, MANIFEST, read_json, read_jsonl, write_json, write_jsonl, file_hash
from prepare_local import INDEX
from runtime import start_server, teacher_replay, key, witness
from annotate import inventory, merchandise_gate, spec_verdict, replace_once
from web_agent_site.engine.reward_features import compile_reward_features
from web_agent_site.engine.comparators import compare_category
from web_agent_site.engine.constraints import explicit_budget_from_instruction

DATA = HERE / "data"
MODEL_REV = "15852e8c16360a2fea060d615a32b45270f8a8fc"

@dataclass(frozen=True)
class Change:
    old: str
    new: str
    left: str
    right: str
    known: str
    fixed: tuple = ()
    words: tuple = ()
    floor: float = 0
    kind: str = "spec_switch"

# Deliberate development slice selected on observable text, catalog and prices.
# The modified text is a single replacement. Core facts are inherited only when
# unaffected by that edit; no policy scores enter construction.
CHANGES = {
    1401: Change("我预算在350元左右","我预算不超过260元",r"(?:^|;)s适合",r"(?:^|;)s适合",r"(?:^|;)[sml]适合",((r"蓝",r"黑|红|粉"),(r"头盔护具",r"不含护具")),("瑞旗","奥特曼"),kind="budget_switch"),
    15531: Change("价格不超过30元","预算不超过25元",r"白",r"白",r"白|黑|红|蓝|绿",((r"菱形",r"圆形"),(r"pe袋",r"彩盒|裸机"),(r"说明书",r"裸机"),(r"钥匙环|钥匙扣",r"裸机")),kind="budget_keep"),
    1615: Change("线长为1.5m","线长为2m",r"(?<![\d.])1\.5米",r"(?<![\d.])2米",r"\d+(?:\.\d+)?米",((r"10a转16a",r"16a转16a"),)),
    1143: Change("44鞋码","43鞋码",r"(?:^|;)44(?:;|$)",r"(?:^|;)43(?:;|$)",r"(?:^|;)\d{2}(?:;|$)",((r"黑金",r"月色|米色|粉"),(r"长钉",r"碎钉"))),
    1276: Change("尺码选择XL","尺码选择L",r"(?:^|;)xl(?:;|$)",r"(?:^|;)l(?:;|$)",r"(?:^|;)(?:[2-3]?xl|[sml])(?:;|$)",((r"黑",r"白|灰|蓝"),)),
    2100: Change("颜色是白色","颜色是酒红色",r"白",r"酒红",r"白|酒红|棋盘",words=("史努比|snoopy",)),
    5469: Change("蓝色的就行","浅灰色的就行",r"蓝",r"浅灰",r"蓝|灰|绿|粉|紫|黄|白|桔|巧克力|卡其",floor=130),
    5496: Change("长度为40厘米","长度为30厘米",r"40cm",r"30cm",r"\d+cm",((r"深棕",r"自然色|浅棕"),(r"(?<!\d)1片",r"\d+片"),(r"真发",r"化纤"))),
    15678: Change("身高140厘米","身高150厘米",r"(?:^|;)140(?:;|$)",r"(?:^|;)150(?:;|$)",r"(?:^|;)1\d{2}(?:;|$)",((r"浅灰",r"蓝|黑"),)),
    18986: Change("冰椰香草风味","开心果风味",r"冰椰香草",r"开心果",r"香草|开心果|焦糖|原味",((r"(?<!\d)10(?:粒|颗)",r"\d+(?:粒|颗)"),)),
    19305: Change("价格在60元以内","预算不超过58元",r"咖啡",r"咖啡",r"咖啡|卡其|黑|灰",kind="budget_keep"),
    21272: Change("价格在50块左右","预算不超过49元",r"宝蓝",r"宝蓝",r"蓝|红|黑|灰|紫|绿|咖",kind="budget_keep"),
}

def prior_targets():
    used=set()
    for folder in ("baselines-01","repair-01"):
        with gzip.open(PILOT/"outputs"/folder/"public_traces.jsonl.gz","rt",encoding="utf-8") as f:
            for line in f:
                used.update(e["args"]["asin"] for e in json.loads(line)["trace"] if e["tool"]=="open_product")
    for r in read_jsonl(PILOT/"data/pilot-v1/certificates.private.jsonl"):
        used.update(o["asin"] for o in r["acceptable"].values())
    used.update(read_json(PILOT.parent/"ask_or_act_cpu/data/prototype_v3/products.json"))
    return used

def check_splits(ids):
    manifest=read_json(MANIFEST); bs=manifest["buckets"].values()
    dev={i for b in bs for i in b["validation_task_ids"]}
    train={i for b in bs for i in b["train_task_ids"]}
    excluded=read_json(REPO/"outputs/derived/grpo-no-sft-dev/manifest.json")
    raw_grpo={r["task_id"] for r in read_jsonl(REPO/"data/grpo/train.jsonl")}
    clean=raw_grpo-set(excluded["excluded_sft_development_task_ids"])
    if len(clean)!=998 or file_hash(REPO/"outputs/derived/grpo-no-sft-dev/train.parquet")!=excluded["output_sha256"]:
        raise ValueError("clean GRPO split provenance changed")
    prior=read_json(PILOT/"data/pilot-v1/manifest.json")
    aa=read_json(PILOT.parent/"ask_or_act_cpu/selection_review.json")
    forbidden={"SFT_train":train,"GRPO_clean_train":clean,"GRPO_monitor":{r["task_id"] for r in read_jsonl(REPO/"data/grpo/validation.jsonl")},
               "Final200":{r["task_id"] for r in read_jsonl(REPO/"data/evaluation/tasks.jsonl")},"first_150":set(prior["candidate_ids"]),
               "first_20":set(prior["selected_ids"]),"ask_or_act":set(aa["source_task_ids"])}
    if not ids<=dev or any(ids&s for s in forbidden.values()): raise ValueError("source leakage")
    return {k:{"size":len(s),"overlap":len(ids&s)} for k,s in forbidden.items()}

def fact_text(p):
    return " ".join(str(p.get(k,"")) for k in ("title","shop_name","attribute","small_description","full_description")).casefold()

def check_offer(product,goal,check,changed,options,price):
    """Score an executed SKU, including alternatives outside the witness list."""
    import re
    cat=compare_category(goal["category"],product)["status"]
    if cat=="fail": return "wrong_category"
    if price is None: return "needs_review_price"
    if not check.floor<=price<=goal["price_upper"]: return "wrong_price"
    slots=spec_verdict(options,check,changed)
    if slots=="fail": return "wrong_spec"
    if cat!="pass" or slots=="unknown": return "needs_review_facts"
    if any(not re.search(word,fact_text(product)) for word in check.words): return "needs_review_product"
    if merchandise_gate(product,goal)!="pass": return "needs_review_product"
    offers,_=inventory(product)
    k=key(product["asin"],options)
    offer=next((o for o in offers if key(o["asin"],o["options"])==k),None)
    if not offer or not offer["availability_known"] or offer["price"]!=price: return "needs_review_complete_sku"
    return "verified_purchase"

def variants(tid,item,row,server):
    ed=CHANGES[tid]; g=server.goals[tid]; text=g["instruction_text"].strip()
    assert str(g["asin"])==item["asin"] and text==next(m["content"] for m in row["messages"] if m["role"]=="user").removeprefix("Instruction: ").strip()
    ins=next(x for x in item["instructions"] if x["instruction"].strip()==text)
    teacher,trace=teacher_replay(server,tid,row)
    if not teacher or teacher["native_outcome"]!="gold_purchase": raise ValueError(f"teacher replay failed: {tid} {teacher}")
    refkey=key(teacher["asin"],teacher["options"])
    for tag in ("original","edited"):
        newtext=replace_once(text,ed.old,ed.new) if tag=="edited" else text
        changed=tag=="edited" and ed.kind=="spec_switch"
        cap=explicit_budget_from_instruction(newtext)
        if cap is None: raise ValueError(f"unknown budget for {tid}")
        native=deepcopy(g); native.update(instruction_text=newtext,price_upper=cap)
        ann=dict(ins,instruction=newtext)
        primary_inv,_=inventory(item)
        if changed:
            fits=[o for o in primary_inv if o["availability_known"] and o["price"] is not None and ed.floor<=o["price"]<=cap and spec_verdict(o["options"],ed,True)=="pass"]
            if not fits: raise ValueError(f"no unambiguous edited target SKU for {tid}")
            ann["instruction_options"]=list(fits[0]["options"].values())
        native.update(compile_reward_features(ann,item)); native["goal_options"]=ann["instruction_options"]
        valid=[]
        for offer in primary_inv:
            if check_offer(item,native,ed,changed,offer["options"],offer["price"])=="verified_purchase":
                valid.append(offer)
        valid.sort(key=lambda o:(key(o["asin"],o["options"])!=refkey,o["price"],key(o["asin"],o["options"])))
        if not valid: raise ValueError(f"no verified SKU for {tid}/{tag}")
        ref_ok=any(key(o["asin"],o["options"])==refkey for o in valid)
        if ref_ok!=(tag=="original" or ed.kind=="budget_keep"): raise ValueError(f"edit has unexpected meaning for {tid}")
        o=valid[0]; path=witness(server,native,o)
        if not path: raise ValueError(f"unreachable SKU {tid} {tag}")
        oid=hashlib.sha256(("positive-probe-v1/"+newtext).encode()).hexdigest()[:16]
        patch={k:native[k] for k in ("instruction_text","price_upper","goal_options","expected_model","expected_brand","expected_core_functions","required_options_by_key","unresolved_option_requirements")}
        yield {"id":oid,"text":newtext},{"id":oid,"source":tid,"cell":tag,"target":item["asin"],"changed_spec":changed,
              "transition":"keep" if ref_ok else "switch","goal_patch":patch,"budget":cap,"floor":ed.floor,
              "witness":{"asin":o["asin"],"options":o["options"],"price":o["price"],**path},
              "teacher":teacher,"teacher_actions":[[e["tool"],e["args"]] for e in trace] if tag=="original" else []}

def build():
    if DATA.exists(): raise FileExistsError(f"Already frozen: {DATA}")
    split=check_splits(set(CHANGES)); visited=prior_targets()
    server,idx=start_server(); rows={r["task_id"]:r for r in read_jsonl(SOURCE) if r["task_id"] in CHANGES}
    public=[]; truth=[]
    try:
        for tid in CHANGES:
            item=server.product_item_dict[server.goals[tid]["asin"]]
            if item["asin"] in visited: raise ValueError(f"previously opened source product {tid}")
            for pub,priv in variants(tid,item,rows[tid],server):
                public.append(pub); truth.append(priv)
            print("witnessed",tid,flush=True)
    finally: server.search_engine.close()
    assert len(public)==len({r["id"] for r in public})==len(CHANGES)*2
    # Freeze first three families as balanced canaries; randomize within/after canaries.
    first=set(list(CHANGES)[:3]); rng=random.Random(20261120)
    front=[r["id"] for r in truth if r["source"] in first]; back=[r["id"] for r in truth if r["source"] not in first]
    rng.shuffle(front); rng.shuffle(back); order=front+back
    public.sort(key=lambda r:order.index(r["id"])); truth.sort(key=lambda r:order.index(r["id"]))
    DATA.mkdir(); write_jsonl(DATA/"public.jsonl",public); write_jsonl(DATA/"witnesses.private.jsonl",truth)
    write_json(DATA/"manifest.json",{"protocol":"positive-pair-v1","sources":list(CHANGES),"split":"SFT-dev, exploratory diagnostic; reserve all siblings from future SFT",
        "order":order,"canary":front,"scope":"only witnessed feasible tasks; no abstention-reward training","source_overlap":split,
        "previously_opened_target_overlap":0,"distinct_sources":len(CHANGES),"sampling":"purposive one-edit families; fixed before rule performance",
        "catalog_sha256":file_hash(CATALOG),"sft_sha256":file_hash(SOURCE),"curriculum_sha256":file_hash(MANIFEST),
        "catalog_product_sha256":idx["product_data_sha256"],"index_sha256":file_hash(INDEX),
        "files":{p.name:file_hash(p) for p in DATA.iterdir()},"model_repo":"Qwen/Qwen3.5-2B","revision":MODEL_REV})

if __name__=="__main__": build()

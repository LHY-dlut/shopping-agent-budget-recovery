"""Independent ID / ASIN / normalized-text leakage check against the actual data files."""
import gzip
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/"upstream"
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def lines(p):return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()]
def norm(t):return re.sub(r"[\W_]+","",unicodedata.normalize("NFKC",t).casefold())
def bigrams(s):return set(zip(s,s[1:]))

def main():
    data=HERE/"data"; manifest=read(data/"manifest.json"); ids=set(manifest["sources"])
    with gzip.open(ROOT/"environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz","rt",encoding="utf-8") as f:
        catalog=json.load(f)
    b=read(ROOT/"data/sft_curriculum/manifest.json")["buckets"].values()
    train=set().union(*(set(x["train_task_ids"]) for x in b))
    dev=set().union(*(set(x["validation_task_ids"]) for x in b))
    def parquet_ids(p):return {r["extra_info"]["task_id"] for r in pq.read_table(p,columns=["extra_info"]).to_pylist()}
    groups={"sft_train":train,"clean_grpo":parquet_ids(ROOT/"outputs/derived/grpo-no-sft-dev/train.parquet"),
            "grpo_monitor":parquet_ids(ROOT/"data/grpo/validation.parquet"),
            "final_ids_only":{r["task_id"] for r in lines(ROOT/"data/evaluation/tasks.jsonl")},
            "old_150":set(read(HERE.parent/"buy_switch_abstain_cpu/data/pilot-v1/manifest.json")["candidate_ids"])}
    targets={str(catalog[i]["asin"]) for i in ids}
    checks={k:{"n":len(s),"ids":sorted(s&ids),"target_asins":sorted(targets & {str(catalog[i]["asin"]) for i in s})} for k,s in groups.items()}
    assert ids<=dev and len(targets)==12 and len(groups["clean_grpo"])==998
    assert all(not (v["ids"] or v["target_asins"]) for v in checks.values())
    traintexts={r["task_id"]:norm(next(m["content"] for m in r["messages"] if m["role"]=="user").removeprefix("Instruction: "))
                for r in lines(ROOT/"data/sft_pure_v4/all.jsonl") if r["task_id"] in train}
    gram={i:bigrams(s) for i,s in traintexts.items()}
    overlaps=[]
    for r in lines(data/"public.jsonl"):
        t=norm(r["text"]);assert t not in traintexts.values();g=bigrams(t)
        score,i=max((len(g&gg)/len(g|gg),i) for i,gg in gram.items())
        overlaps.append({"id":r["id"],"nearest_train_id":i,"bigram_jaccard":score})
    doc={"status":"PASSED_CPU","source_split":"SFT development only","ids_and_target_asins":checks,
         "normalized_exact_matches_with_sft_train":0,"max_train_text_bigram_jaccard":max(r["bigram_jaccard"] for r in overlaps),
         "lexical_neighbours":overlaps,"scope":"lexical check only; not a claim of semantic or pretraining decontamination"}
    (HERE/"checks/split-audit.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(doc["status"],len(overlaps),"texts; max train bigram Jaccard",doc["max_train_text_bigram_jaccard"])
if __name__=="__main__": main()

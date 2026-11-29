"""Freeze paired training mixes after local replay and real Qwen template/mask checks."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]/"upstream"
PROBE=HERE.parent/"base_rule_pairs"
sys.path.insert(0,str(REPO/"src"))
from shopping_grpo.training.sft.dataset import inspect_supervised_example,normalize_messages_for_chat_template

SEED=20261120
MAX_LENGTH=8192
ARMS=("standard","focused")
TAGS=("return_to_detail","direct_verified_buy","continued_after_overbudget")

def read(p):return json.loads(p.read_text(encoding="utf-8"))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class TextProcessor:
    def __init__(self):
        folder=PROBE/".cache/tokenizer"
        metadata=read(REPO/"outputs/handoff/stage-b/download-metadata.json")
        files={r["path"]:r["sha256"] for r in metadata["files"]}
        for f in ("tokenizer.json","chat_template.jinja"):
            if digest(folder/f)!=files[f]:raise ValueError(f"unexpected {f}")
        self.tokenizer=Tokenizer.from_file(str(folder/"tokenizer.json"))
        self.template=_compile_jinja_template((folder/"chat_template.jinja").read_text(encoding="utf-8"))

    def apply_chat_template(self,messages,*,tools,tokenize,add_generation_prompt,enable_thinking):
        assert tokenize is False and enable_thinking is False
        return self.template.render(messages=messages,tools=tools,add_generation_prompt=add_generation_prompt,enable_thinking=False)

    def __call__(self,text,add_special_tokens=False):
        return {"input_ids":self.tokenizer.encode(text,add_special_tokens=add_special_tokens).ids}

def run():
    dest=HERE/"data"
    if dest.exists(): raise FileExistsError("Refusing to overwrite the frozen pilot")
    proc=TextProcessor()
    profile=REPO/"outputs/handoff/stage-b/tokenizer-20261029T152138Z/token_per_task.jsonl"
    lengths={r["task_id"]:r["total_tokens"] for r in map(json.loads,profile.read_text(encoding="utf-8").splitlines())}
    training_ids={i for b in read(REPO/"data/sft_curriculum/manifest.json")["buckets"].values() for i in b["train_task_ids"]}
    development={i for b in read(REPO/"data/sft_curriculum/manifest.json")["buckets"].values() for i in b["validation_task_ids"]}
    final={r["task_id"] for r in map(json.loads,(REPO/"data/evaluation/tasks.jsonl").read_text(encoding="utf-8").splitlines())}
    heldout=set(read(PROBE/"data/manifest.json")["sources"])
    calibrations={}
    for l in (REPO/"data/sft_pure_v4/all.jsonl").open(encoding="utf-8"):
        r=json.loads(l)
        if r['task_id'] not in training_ids: continue
        text=proc.apply_chat_template(normalize_messages_for_chat_template(r["messages"]),tools=r["tools"],tokenize=False,add_generation_prompt=False,enable_thinking=False)
        actual=len(proc(text)["input_ids"]); assert actual==lengths[r["task_id"]]
        calibrations[r["task_id"]]=actual
        if len(calibrations)==3:break
    items={}
    with gzip.open(HERE/".cache/replays.jsonl.gz","rt",encoding="utf-8") as f:
        for line in f:
            x=json.loads(line); row=x["data"]; info=x["facts"]; tid=row["task_id"]
            messages=normalize_messages_for_chat_template(row["messages"])
            ids=proc(proc.apply_chat_template(messages,tools=row["tools"],tokenize=False,add_generation_prompt=False,enable_thinking=False))["input_ids"]
            if len(ids)<=MAX_LENGTH:items[tid]=(row,dict(info,tokens=len(ids)))
    if len(items)<64:raise ValueError(f"only {len(items)} complete fitting rows")
    ids=list(items); rng=random.Random(SEED);rng.shuffle(ids)
    core=ids[:64]
    if not set(core)<=training_ids or set(core)&(development|heldout|final): raise ValueError("leakage")
    for tid in core:
        row,info=items[tid]
        checked=inspect_supervised_example(row["messages"],row["tools"],proc,MAX_LENGTH,proc)
        if checked["status"]!="KEPT" or checked["total_tokens"]!=info["tokens"]:raise ValueError(f"mask failure on {tid}: {checked['reason']}")
        info["supervised"]=checked["supervised_tokens"]
    # Each arm sees all 64 sources and 32 additional full trajectories. The
    # standard arm samples the extra sources uniformly. Match on length and
    # supervised-token count while prioritizing recovery, price checks and closing.
    standard=rng.sample(core,32)
    def priority(i):
        a=items[i][1]
        return 3*a["continued_after_overbudget"]+2*a["return_to_detail"]+a["direct_verified_buy"]
    remaining=set(core); focused=[]
    for tid in standard:
        ref=items[tid][1]
        def distance(i):
            a=items[i][1]
            return abs(a["tokens"]/ref["tokens"]-1)+abs(a["supervised"]/ref["supervised"]-1)
        nearby=[i for i in remaining if distance(i)<=0.28]
        if not nearby:nearby=sorted(remaining,key=lambda i:(distance(i),i))[:1]
        i=min(nearby,key=lambda i:(-priority(i),distance(i),i))
        remaining.remove(i);focused.append(i)
    schedule=list(range(96));rng.shuffle(schedule)
    audit=read(HERE/".cache/replay-audit.json")
    stats={}; out={}
    for name,repeats in zip(ARMS,(standard,focused)):
        source=core+repeats
        rows=[dict(items[source[j]][0],trajectory_id=f"{name}-{k}-{source[j]}") for k,j in enumerate(schedule)]
        sums={key:sum(items[i][1][key] for i in source) for key in ("tokens","supervised","actions",*TAGS)}
        stats[name]=dict(sums,rows=len(rows),sources=len(set(source)),repeats=repeats,min_length=min(items[i][1]["tokens"] for i in core),max_length=max(items[i][1]["tokens"] for i in core))
        out[name]=rows
    manifest={"design":"same 64 successful train sources and shuffled row positions; random vs behavior-enriched 32 repeats",
              "seed_for_selection":SEED,"base_revision":"15852e8c16360a2fea060d615a32b45270f8a8fc","max_length":MAX_LENGTH,
              "replayed_candidates":audit["replayed"],"fitting_candidates":len(items),"source_sha256":audit["source_sha256"],
              "source_split":"SFT train","dev_overlap":len(set(core)&development),"final_overlap":len(set(core)&final),
              "paired_probe_overlap":len(set(core)&heldout),"calibration_train_lengths":calibrations,
              "common_sources":core,"arms":stats,"gradient_accumulation":2,"batch":1,"max_steps":48,"training_seed":42,
              "relative_token_difference":{k:stats["focused"][k]/stats["standard"][k]-1 for k in ("tokens","supervised")}}
    if any(abs(v)>.05 for v in manifest["relative_token_difference"].values()):raise ValueError(f"token budget mismatch: {manifest['relative_token_difference']}")
    if sum(priority(i) for i in focused)<=sum(priority(i) for i in standard):raise ValueError("no intervention contrast")
    dest.mkdir()
    for name,rows in out.items():
        path=dest/(name+".jsonl")
        path.write_bytes(''.join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode())
        stats[name]["sha256"]=digest(path)
    (dest/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({k:{f:v for f,v in s.items() if f!="repeats"} for k,s in stats.items()},ensure_ascii=False,indent=2))
    print("token differences",manifest["relative_token_difference"])

if __name__=="__main__":run()

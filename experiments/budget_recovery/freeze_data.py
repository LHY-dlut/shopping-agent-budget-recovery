"""Freeze optimizer inputs with the pinned Qwen tokenizer and the actual SFT loss mask."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from shopping_brief import brief

HERE=Path(__file__).resolve().parent
EXP=HERE.parent
sys.path.insert(0,str(EXP/"continuous_sft"))
from freeze import TextProcessor, inspect_supervised_example

LIMIT=8192
SEED=42
PARENT_SHA="97c5d8fc1ffceace9d6d370ce64b2e66e8c5f1ecee9c286fe39c21d34bb5d851"


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def lines(p):return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def dump(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")


def jsonl(p,rows):
    with p.open("w",encoding="utf-8",newline="\n") as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")


def main():
    dest=HERE/"data";native=HERE/"native"
    if dest.exists():raise FileExistsError(dest)
    summary=read(native/"summary.json")
    if any(digest(native/p)!=h for p,h in summary["files"].items()):raise ValueError("native witness changed")
    cases={r["id"]:r for r in lines(native/"cases.private.jsonl")}
    proofs={r["pair"]:r for r in lines(native/"witnesses.private.jsonl")}
    dev={k for k,c in cases.items() if c["split"]=="pilot_dev"}
    train=set(cases)-dev
    def used(groups):
        return ({s for k in groups for s in cases[k]["sources"]},
                {cases[k][n]["asin"] for k in groups for n in ("cheap","expensive")})
    a,b=used(train),used(dev)
    if a[0]&b[0] or a[1]&b[1]:raise ValueError("train/dev overlap")
    # Local 3.14 has Transformers and the real pinned tokenizer but no ShopSimulator.
    # Both runtimes render the public brief through the same dependency-free function.
    processor=TextProcessor()
    stats={name:Counter() for name in ("control","paired")}
    rows={name:[] for name in stats};excluded=[];kept=[];lengths=[];seen=set()
    def encode(row):
        report=inspect_supervised_example(row["messages"],row["tools"],processor,LIMIT,processor)
        return {k:report.get(k) for k in ("status","reason","total_tokens","supervised_tokens")}
    with gzip.open(native/"training-candidates.jsonl.gz","rt",encoding="utf-8") as f:
        for group in map(json.loads,f):
            k=group["id"]
            if k not in train or k in seen:raise ValueError("unexpected training case")
            seen.add(k)
            encoded={n:encode(group[n]) for n in ("positive","repair","control")}
            lengths.append({"pair":k,"route":cases[k]["route"],"samples":encoded})
            if any(v["status"]!="KEPT" for v in encoded.values()):
                if any(v["status"]!="KEPT" and v["reason"]!="over_length" for v in encoded.values()):
                    raise ValueError(f"tokenization or assistant mask failed: {k} {encoded}")
                excluded.append(k);continue
            if group["repair"]["messages"][2:]!=group["control"]["messages"][2:] or encoded["repair"]["supervised_tokens"]!=encoded["control"]["supervised_tokens"]:
                raise ValueError("counterfactual changes action labels or page history")
            kept.append(k)
            for arm,branch in (("paired","repair"),("control","control")):
                for route in ("positive",branch):
                    rid=k+("-buy" if route=="positive" else "-recover")
                    rows[arm].append(dict(task_id=group["source"],trajectory_id=rid,**group[route]))
                    info=encoded[route];s=stats[arm]
                    s["input_tokens"]+=info["total_tokens"];s["assistant_tokens"]+=info["supervised_tokens"]
                    s["rows"]+=1;s["max_length_observed"]=max(s["max_length_observed"],info["total_tokens"])
    if seen!=train or not kept:raise ValueError("incomplete train coverage")
    order=list(range(len(rows["control"])));random.Random(SEED).shuffle(order)
    for arm in rows:rows[arm]=[rows[arm][i] for i in order]
    ck=EXP/"continuous_sft/checks/a98-20261120-1935/standard"
    parent=read(ck/"merge_manifest.json")
    store=ck/"standard.adapter.tar.gz"
    if digest(store)!=(ck/"standard.adapter.tar.gz.sha256").read_text().split()[0] or PARENT_SHA not in (ck/"weights.sha256").read_text().split():
        raise ValueError("previous checkpoint receipt or adapter changed")
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        out=Path(temp)/"data";out.mkdir()
        for arm in rows:jsonl(out/(arm+".jsonl"),rows[arm])
        public=[];private=[]
        # Use the same public strings that the real grader and model will consume.
        native_public=[{"pair":k,"cell":cell,"text":brief(cases[k],cell)} for k in sorted(dev)
                       for cell in ("within","switch","neither")]
        for row in native_public:
            k,cell=row["pair"],row["cell"]
            if k not in dev or cell not in ("within","switch","neither"):raise ValueError("foreign public row")
            oid=hashlib.sha256(("recovery-v1/"+row["text"]).encode()).hexdigest()[:18]
            public.append({"id":oid,"text":row["text"]})
            private.append({"id":oid,"pair":k,"cell":cell,"route":cases[k]["route"],
                            "sources":cases[k]["sources"],"witness":proofs[k][cell]})
        if len({r["id"] for r in public})!=3*len(dev) or len(public)!=3*len(dev):raise ValueError("dev denominator mismatch")
        jsonl(out/"dev.public.jsonl",public);jsonl(out/"dev.private.jsonl",private)
        jsonl(out/"token-profile.jsonl",lengths)
        visible=set()
        for row in rows["paired"]:
            for msg in row["messages"]:
                if msg["role"]=="tool":
                    visible.update(o["asin"] for o in json.loads(msg["content"]).get("products",[]))
        manifest={"schema":"two-approved-offers-v1","design":"same actions, terminal SKUs and public pages. Only the public cap on the recovery demonstration changes.",
                  "native_inputs":summary["files"],"native_index_sha256":summary["index_sha256"],
                  "parent_revision":parent["source"]["base_revision"],"parent_merged":parent["output"],"parent_weight_sha256":PARENT_SHA,
                  "parent_adapter_sha256":(ck/"weights.sha256").read_text().split()[0],"parent_archive_sha256":digest(store),
                  "limit":LIMIT,"seed":SEED,"optimizer_steps":len(kept),"batch_size":1,"gradient_accumulation":2,
                  "train_before_length":sorted(train),"train":sorted(kept),"both_arms_excluded_overlength":excluded,"pilot_dev":sorted(dev),
                  "train_route_counts":Counter(cases[k]["route"] for k in kept),"dev_route_counts":Counter(cases[k]["route"] for k in dev),
                  "active_train_sources":sorted(used(kept)[0]),"dev_sources":sorted(b[0]),"target_asin_overlap":len(used(kept)[1]&b[1]),
                  "dev_target_asins_seen_as_training_search_results":sorted(visible&b[1]),"arms":stats,
                  "dev_order":[r["id"] for r in public],"files":{p.name:digest(p) for p in out.iterdir()}}
        dump(out/"manifest.json",manifest);out.rename(dest)
    print("complete matching pairs",len(kept),"excluded for length",len(excluded),"dev",len(dev),stats)

if __name__=="__main__":main()

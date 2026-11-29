"""Screen, replay, enumerate and freeze the train-only pilot before running rules."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from annotate import CELLS,CatalogOracle,make_case
from review import EDITS
from runtime import start_server,teacher_replay
from sources import HERE,CATALOG,MANIFEST,SOURCE,screen,file_hash,write_json,write_jsonl,REPO

def build(output):
    if output.exists(): raise FileExistsError(output)
    catalog,rows,pool,counts=screen()
    if len(EDITS)!=20 or not set(EDITS)<=set(pool): raise ValueError("source review outside the frozen screen")
    server,im=start_server()
    oracle=CatalogOracle(server); cases=[]; public=[]; replays=[]; audits=[]
    for tid,edit in EDITS.items():
        item=pool[tid]
        if str(server.goals[tid]["asin"])!=str(item["product"]["asin"]): raise ValueError(f"source mapping mismatch {tid}")
        ref,trace=teacher_replay(server,tid,rows[tid])
        replays.append({"source_id":tid,"terminal":ref,"trace":trace})
        if not ref or not ref["asin"]: raise ValueError(f"teacher reference unavailable {tid}: {ref}")
        for cell in CELLS:
            task,goal=make_case(tid,cell,item,server)
            truth=oracle.annotate(task,goal,ref)
            cases.append(truth); public.append({"id":task["id"],"text":task["text"]})
        audits.append({"source_id":tid,"original_text":item["instruction"],"native_outcome":ref["native_outcome"],
                       "original_asin":ref["asin"],"original_options":ref["options"],"reference_price":ref["price"],
                       "budget":item["budget"],"option_edit":[edit.old,edit.new],"keep_and_tight_caps":[edit.keep,edit.tight],
                       "note":edit.note,"category":item["product"]["category"]})
        print(tid,ref["native_outcome"],[(t["cell"],t["label"],len(t["acceptable"]),len(t["uncertain"])) for t in cases[-len(CELLS):]],flush=True)
    server.search_engine.close()
    output.mkdir(parents=True)
    write_jsonl(output/"tasks.public.jsonl",public); write_jsonl(output/"certificates.private.jsonl",cases)
    write_jsonl(output/"source_review.jsonl",audits)
    with gzip.open(output/"teacher_replays.jsonl.gz","wt",encoding="utf-8") as f:
        for r in replays: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    bindings=[CATALOG,MANIFEST,SOURCE,HERE/"review.py",HERE/"annotate.py",HERE/"runtime.py",HERE/"sources.py",
              HERE/"prepare_local.py",HERE/"build_pilot.py",HERE/"rules.py",HERE.parent/"ask_or_act_cpu/build.py",
              HERE.parent/"ask_or_act_cpu/common.py",REPO/"environments/ShopSimulator/shop_env/web_agent_site/engine/reward.py",
              REPO/"environments/ShopSimulator/shop_env/web_agent_site/engine/variant_price.py",
              REPO/"environments/ShopSimulator/shop_env/web_agent_site/envs/web_agent_text_env.py"]
    write_json(output/"manifest.json",{"schema":"constraint-contrast-pilot-v1","source_split":"SFT train only; source catalog tag=train",
        "source_screen":counts,"candidate_ids":sorted(pool),"selected_ids":list(EDITS),"world":im,
        "variant_counts":dict(Counter(c["label"] for c in cases)),"cells":CELLS,
        "selection":"purposive review for meaningful price/spec boundaries, several product families; no policy results used",
        "evaluation":"exhaustive frozen catalog, native v3 product evidence + reviewed semantic SKU fields, incomplete evidence remains unknown",
        "inputs":{p.relative_to(REPO.parent).as_posix():file_hash(p) for p in bindings},
        "files":{p.name:file_hash(p) for p in output.iterdir() if p.is_file()}})

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--output",type=Path,default=HERE/"data/pilot-v1")
    build(parser.parse_args().output)

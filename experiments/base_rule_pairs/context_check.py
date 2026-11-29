"""CPU-only token accounting on the exact public chat prefixes from saved actions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]/"upstream"
sys.path[:0]=[str(REPO),str(REPO/"src"),str(REPO/"environments/ShopSimulator/shop_env"),str(HERE.parent/"buy_switch_abstain_cpu")]
from agents import PROMPT,TOOLS,DECODE,WINDOW,public_page
from scripts.diagnose_model import requests_for_probe
from types import SimpleNamespace
from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

def run(fetch):
    meta=json.loads((REPO/"outputs/handoff/stage-b/download-metadata.json").read_text(encoding="utf-8"))
    cache=HERE/".cache/tokenizer"; cache.mkdir(parents=True,exist_ok=True)
    for entry in meta["files"]:
        name=entry["path"]
        if name not in {"chat_template.jinja","tokenizer.json","tokenizer_config.json"}:continue
        path=cache/name
        if not path.exists() and fetch:
            with urlopen(f"https://huggingface.co/{meta['repo_id']}/resolve/{meta['revision']}/{name}",timeout=30) as r:
                blob=r.read(entry["bytes"]+1)
            if hashlib.sha256(blob).hexdigest()!=entry["sha256"]: raise ValueError(f"download hash mismatch {name}")
            path.write_bytes(blob)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]: raise ValueError(f"local digest mismatch {name}")
    tpl=_compile_jinja_template((cache/"chat_template.jinja").read_text(encoding="utf-8"))
    tok=Tokenizer.from_file(str(cache/"tokenizer.json"))
    def tokens(messages,tools):
        s=tpl.render(messages=messages,tools=tools,add_generation_prompt=True,enable_thinking=False)
        return len(tok.encode(s,add_special_tokens=False).ids)
    calibration={n:tokens(body["messages"],body.get("tools")) for n,body in requests_for_probe(SimpleNamespace(max_new_tokens=128))}
    if calibration!={"short_text":18,"tool_schema":340}: raise ValueError(f"previous real processor counts differ: {calibration}")
    texts={r["id"]:r["text"] for r in map(json.loads,(HERE/"data/public.jsonl").read_text(encoding="utf-8").splitlines())}
    counts=[]
    folders=[HERE/"outputs/paired-40k"/arm for arm in ("guard_research","guard_scoped_research")]+[HERE/"outputs/fixtures-40k/fixture"]
    for folder in folders:
        for p in sorted(folder.glob("*.trace.json.gz")):
            with gzip.open(p,"rt",encoding="utf-8") as f: steps=json.load(f)["steps"]
            i=p.name.split(".")[0]
            init={"observation_version":"shopping-observation-v2","page_type":"search_home","search_available":True,"actions":["search"]}
            messages=[{"role":"system","content":PROMPT},{"role":"user","content":texts[i]+"\n"+public_page(init)}]
            lengths=[]
            for j,e in enumerate(steps,1):
                lengths.append(tokens(messages,TOOLS))
                # vLLM's chat parser deserializes function arguments before rendering the HF template.
                call={"id":str(j),"type":"function","function":{"name":e["tool"],"arguments":e["args"]}}
                messages.append({"role":"assistant","content":None,"tool_calls":[call]})
                if not e["observation"].get("done"):
                    messages.append({"role":"tool","tool_call_id":str(j),"name":e["tool"],"content":public_page(e["observation"])})
            counts.append({"arm":folder.name,"id":i,"turns":len(lengths),"max_input":max(lengths),"inputs":lengths})
    assert len(counts)==3*len(texts)
    limit=WINDOW-DECODE["max_tokens"]
    report={"weights_loaded":False,"calibration":calibration,"revision":meta["revision"],"input_limit":limit,
            "max_input":max(r["max_input"] for r in counts),"episodes_over":sum(r["max_input"]>limit for r in counts),
            "turns_over":sum(v>limit for r in counts for v in r["inputs"]),"turns":sum(r["turns"] for r in counts),
            "scope":"actual rules and witness prefixes with canonical assistant tool calls, future Base trajectories unknown","rows":counts}
    (HERE/"checks/context-40k.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print({k:v for k,v in report.items() if k!="rows"})

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--fetch-tokenizer",action="store_true");run(ap.parse_args().fetch_tokenizer)

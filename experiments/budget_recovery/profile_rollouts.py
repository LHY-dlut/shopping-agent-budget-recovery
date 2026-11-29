"""Estimate served prompt lengths on verified CPU traces with fixed public call IDs."""
import gzip
import json
from freeze_data import HERE, TextProcessor, lines, read, dump
from shopping_grpo.training.sft.dataset import normalize_messages_for_chat_template


def main():
    data=HERE/"data";m=read(data/"manifest.json")
    pub={r["id"]:r["text"] for r in lines(data/"dev.public.jsonl")}
    example=lines(data/"paired.jsonl")[0]
    system=example["messages"][0]
    home=json.loads(example["messages"][1]["content"].rsplit("\n",1)[1])
    if home["page_type"]!="search_home":raise ValueError("wrong initial page")
    proc=TextProcessor();counts=[]
    compact=lambda obj:json.dumps(obj,ensure_ascii=False,separators=(",",":"))
    for oid in m["dev_order"]:
        transcript=HERE/"outputs/cpu/checkout/recover"/(oid+".trace.json.gz")
        with gzip.open(transcript,"rt",encoding="utf-8") as f:traj=json.load(f)
        msgs=[system,{"role":"user","content":pub[oid]+"\n"+compact(home)}]
        before=[];fork=traj["prefix_steps"]
        for i,step in enumerate(traj["steps"]):
            if i>=fork:
                text=proc.apply_chat_template(normalize_messages_for_chat_template(msgs),tools=example["tools"],tokenize=False,
                                              add_generation_prompt=True,enable_thinking=False)
                before.append(len(proc(text)["input_ids"]))
            name=step["tool"];cid=f"call_{i+1}"
            msgs.extend([{"role":"assistant","content":None,"tool_calls":[{"id":cid,"type":"function",
                          "function":{"name":name,"arguments":compact(step["args"])}}]},
                         {"role":"tool","tool_call_id":cid,"name":name,"content":compact(step["observation"])}])
        counts.append({"id":oid,"checkout_tokens":before[0],"peak_prompt_tokens":max(before)})
    peak=max(r["peak_prompt_tokens"] for r in counts)
    dump(HERE/"audit/context.json",{"tasks":len(counts),"max_witness_prompt":peak,"response_cap":256,
         "served_context":40960,"observed_witnesses_within_context":sum(r["peak_prompt_tokens"]+256<=40960 for r in counts),
         "scope":"public scripted recovery paths, canonical tool-call IDs; future model paths may be longer", "records":counts})
    print(len(counts),"tasks","peak known input",peak,"plus 256 output")

if __name__=="__main__":main()

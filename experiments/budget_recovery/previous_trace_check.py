"""Apply the public cap veto to recorded A98 actions, without simulating a new response."""
from collections import Counter
import gzip
import json
import re
from screen import HERE, PREVIOUS, PRIOR, read_json, write_json
from recovery_protocol import budget_veto, signature


def main():
    frozen=read_json(PREVIOUS/"data/budget-probe.json")
    with gzip.open(PRIOR/"teacher_replays.jsonl.gz","rt",encoding="utf-8") as f:
        pages={r["source_id"]:r["trace"][-2]["observation"] for r in map(json.loads,f)}
    root=PREVIOUS/"outputs/a98-20261120-1935/budget-history/standard"
    counts={c:Counter() for c in ("within","over")}
    for case in frozen["cases"]:
        s=case["source"];page=pages[s]
        if signature(page)!=case["page_hash"]:raise ValueError("prior public page changed")
        for cell in counts:
            row=read_json(root/f"{s}-{cell}.json")
            caps=re.findall(r"预算不超过(\d+(?:\.\d+)?)元",case[cell])
            if len(caps)!=1:raise ValueError("ambiguous original public cap")
            if row["action"]!="buy_now":
                counts[cell]["other_decision"]+=1;continue
            reason=budget_veto(f"总价不超过{caps[0]}元",page)
            counts[cell]["would_block" if reason else "would_allow"]+=1
    report={"scope":"offline only, already observed first model action; original explicit-cap phrase normalized; no follow-up model decision",
            "actual_model":"A98 standard SFT","counts":counts}
    write_json(HERE/"audit/previous-trace-shadow.json",report)
    print(dict(counts))

if __name__=="__main__":main()

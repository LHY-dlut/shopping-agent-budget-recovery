"""Replay two possible natural-language SKU equivalents for independent review only."""
import csv
from copy import deepcopy
from screen import HERE, read_jsonl, start_server, episode, execute, write_json
from recovery_protocol import select, switch_to_other, signature, normalize_option_text

REVIEW={
    8068:("预算在200块以内","贴花款红色+盖+油浮+开关",240,200,
          "同款红色贴花油箱附带配件。核对原需求是否允许这些额外配件。"),
    17957:("价格在600以内","300# 全新正装会员礼",950,650,
           "原文未指定色号。核对另一正装色号是否同为所要求的 30g 成品。"),
}


def main():
    used={i for c in read_jsonl(HERE/"native/cases.private.jsonl") for i in c["sources"]}
    if used&REVIEW.keys():raise ValueError("review-only source in the pilot")
    screen={r["source"]:r for r in read_jsonl(HERE/"audit/screen.jsonl")}
    server,_=start_server();reviews=[];worksheet=[]
    try:
        for tid,(phrase,alternative,high,low,note) in REVIEW.items():
            row=screen[tid];ref=row["reference"];text=row["instruction"]
            matches=[o for o in row["alternatives"] if o["asin"]==ref["asin"]
                     and normalize_option_text(alternative) in {normalize_option_text(v) for v in o["options"].values()}]
            if len(matches)!=1 or text.count(phrase)!=1:raise ValueError("ambiguous proposal")
            alt=matches[0];p=server.product_item_dict[ref["asin"]]
            if not ref["price"]<=low<alt["price"]<=high:raise ValueError("incorrect cap pair")
            rows=[]
            for cap in (high,low):
                request=text.replace(phrase,f"预算不超过{cap}元")
                goal=dict(server.goals[tid],instruction_text=request,price_upper=cap)
                with episode(server,goal) as env:
                    execute(env,"search_products",{"query":row["query"]});execute(env,"open_product",{"asin":alt["asin"]})
                    select(env,alt);state=signature(env.obs)
                    if cap==low:switch_to_other(env,{"cheap":ref})
                    execute(env,"buy_now",{})
                    if not env.terminal or not server.user_sessions[env.env.session]["verbose_info"]["reward_valid"]:raise ValueError("unverified terminal")
                    rows.append({"request":request,"checkout_hash":state,"terminal":env.terminal,"actions":[[s["tool"],s["args"]] for s in env.trace]})
            if rows[0]["checkout_hash"]!=rows[1]["checkout_hash"]:raise ValueError("unmatched decision states")
            reviews.append({"source":tid,"review_status":"PENDING_INDEPENDENT_SEMANTIC_REVIEW","evidence":rows,"reason":note})
            for o in ((ref,alt) if tid%2 else (alt,ref)):
                worksheet.append([tid,text.replace(phrase,"〔预算单独评定〕"),p["title"]," / ".join(p.get("attribute") or []),
                                  " / ".join(o["options"].values()),"","",""])
    finally:server.search_engine.close()
    write_json(HERE/"audit/semantic-review-evidence.json",reviews)
    with (HERE/"audit/semantic-review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["source","只评非价格要求","商品标题","属性","实际所选规格","满足/不满足/证据不足","依据","复核人"])
        w.writerows(worksheet)
    print("review-only sources",len(reviews),"native replays",sum(len(r["evidence"]) for r in reviews))

if __name__=="__main__":main()

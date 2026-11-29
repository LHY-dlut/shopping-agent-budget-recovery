"""Audit original non-price annotations across the complete equal-leaf catalog."""
from collections import defaultdict
from screen import HERE, SUCCESS, evaluate_purchase, file_hash, key, priced_offers, read_json, read_jsonl, start_server, write_json
from web_agent_site.engine.reward_features import canonicalize_option_axis, normalize_option_text


def main():
    screened = read_jsonl(HERE/"audit/screen.jsonl")
    server, _ = start_server()
    groups = defaultdict(list)
    for product in server.product_item_dict.values():
        groups[product["category"]].append(product)
    stock = {}
    results = {}
    try:
        for row in screened:
            if row["status"] != "screened":
                continue
            goal = dict(server.goals[row["source"]],price_upper=None)
            ref = row["reference"]
            req = {axis:normalize_option_text(v["value"]) for axis,v in goal["required_options_by_key"].items()}
            unresolved = {normalize_option_text(v["value"]) for v in goal["unresolved_option_requirements"]}
            matches=[]
            for product in groups[row["category"]]:
                axes={canonicalize_option_axis(axis):{normalize_option_text(v["value"]) for v in vs}
                      for axis,vs in (product.get("customization_options") or {}).items()}
                if any(v not in axes.get(axis,set()) for axis,v in req.items()) or not unresolved<=set().union(*axes.values()):
                    continue
                asin=product["asin"]
                if asin not in stock:
                    stock[asin]=priced_offers(product)
                for offer in stock[asin]:
                    if offer["price"]==ref["price"] or key(asin,offer["options"])==key(ref["asin"],ref["options"]):
                        continue
                    native=evaluate_purchase(product,goal,selected_options=offer["options"])
                    if native.reward_valid and native.reward_type in SUCCESS:
                        matches.append({"asin":asin,"options":offer["options"],"price":offer["price"]})
            if matches:results[row["source"]]=matches
    finally:
        server.search_engine.close()
    out=HERE/"audit/natural-catalog.json"
    if out.exists():raise FileExistsError(out)
    write_json(out,{"scope":"all equal-leaf products, complete known-stock SKUs, original non-price Reward v3 fields",
                    "screen_sha256":file_hash(HERE/"audit/screen.jsonl"),"sources_checked":len(screened),
                    "sources_with_candidates":len(results),"candidates":results})
    print("sources with native-satisfying different-price offer",len(results),"of",len(screened))

if __name__=="__main__":
    main()

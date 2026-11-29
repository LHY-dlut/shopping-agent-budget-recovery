"""Independent, catalog-wide reference labels and legal purchase witnesses."""
from collections import Counter
from copy import deepcopy
from itertools import product as combinations
import math
import re
from review import EDITS
from runtime import key,witness
from web_agent_site.engine.comparators import compare_category
from web_agent_site.engine.constraints import explicit_budget_from_instruction
from web_agent_site.engine.reward import evaluate_purchase
from web_agent_site.engine.reward_features import compile_reward_features,normalize_option_text
from web_agent_site.engine.variant_price import resolve_variant_price

CELLS=("original","keep_budget","change_spec","tight_budget","changed_spec_tight_budget")

def replace_once(text,old,new):
    if text.count(old)!=1: raise ValueError(f"ambiguous edit: {old!r} in {text}")
    return text.replace(old,new,1)

def spec_verdict(options, edit, changed):
    value=";".join(normalize_option_text(s) for s in options.values())
    tests=[(edit.right if changed else edit.left,edit.known),*edit.fixed]
    levels=[("pass" if re.search(yes,value) else "fail" if re.search(known,value) else "unknown")
            for yes,known in tests]
    return "fail" if "fail" in levels else "unknown" if "unknown" in levels else "pass"

def make_case(tid,cell,item,server):
    edit=EDITS[tid]; changed=cell in {"change_spec","changed_spec_tight_budget"}
    request=item["instruction"]
    if changed: request=replace_once(request,edit.old,edit.new)
    if cell in {"keep_budget","tight_budget","changed_spec_tight_budget"}:
        cap=edit.keep if cell=="keep_budget" else edit.tight
        request=replace_once(request,edit.money,f"预算不超过{cap}元")
        if explicit_budget_from_instruction(request)!=cap: raise ValueError(f"unparsed budget {request}")
    else:
        cap=item["budget"]
    native=deepcopy(server.goals[tid]); assert native["instruction_text"].strip()==item["instruction"]
    ins=dict(item["record"],instruction=request)
    if changed:
        # Only the reference engine's legacy literal-option score uses this annotation.
        # The primary metric accepts semantic equivalents across ASINs via spec_verdict.
        candidates=[o for o in item["offers"] if spec_verdict(o["options"],edit,True)=="pass"]
        ins["instruction_options"]=list(candidates[0]["options"].values()) if candidates else [edit.new]
    native.update(compile_reward_features(ins,server.product_item_dict[native["asin"]]))
    native.update(instruction_text=request,price_upper=cap,goal_options=ins["instruction_options"])
    return {"source_id":tid,"cell":cell,"id":f"{tid}-{cell}","text":request,"budget":cap,"changed":changed},native

def merchandise_gate(p,g):
    # Let the existing evaluator check affirmative product-level evidence. Remove only
    # price and literal option requirements here; both are scored per complete SKU below.
    goal=dict(g,price_upper=None,required_options_by_key={},unresolved_option_requirements=[])
    score=evaluate_purchase(p,goal,selected_options={})
    checks=[r["status"] for d in score.evidence["preference_scoring"]["dimensions"].values() for r in d["results"]]
    return "fail" if "fail" in checks else "unknown" if "unverifiable" in checks else "pass"

def inventory(p):
    """Use raw availability and real upstream final-price resolution; incomplete records remain unknown."""
    axes=p.get("customization_options") or {}
    if not isinstance(axes,dict) or any(not isinstance(v,list) or not v for v in axes.values()):
        return [],["incomplete_axes"]
    if math.prod(len(v) for v in axes.values())>10000: return [],["uncertified_combination_count"]
    declared=p.get("variant_combinations")
    offers=[]; warnings=[]
    if declared: return [],["explicit_combination_inventory_requires_review"]
    seen=set()
    for entries in combinations(*axes.values()):
        if any(not isinstance(v,dict) or not v.get("value") for v in entries):
            warnings.append("missing_option"); continue
        if any(v.get("is_available") is False for v in entries): continue
        options={axis:v["value"] for axis,v in zip(axes,entries)}
        identity=key(p["asin"],options)
        if identity in seen: warnings.append("duplicate_normalized_option"); continue
        seen.add(identity)
        price=resolve_variant_price(p,options)
        amount=price.get("price") if price["status"]=="pass" else None
        offers.append(dict(asin=p["asin"],options=options,price=amount,method=price["method"],
                           availability_known=all(v.get("is_available") is True for v in entries)))
    return offers,warnings

class CatalogOracle:
    def __init__(self,server):
        self.server=server
        self.scopes={}; self.family={}; self.stock={}; self.witnesses={}

    def annotate(self,case,goal,reference):
        server=self.server; tid=case["source_id"]; ed=EDITS[tid]
        category=goal["category"]
        if category not in self.scopes:
            buckets={"pass":[],"fail":0,"unverifiable":[]}
            for a,p in server.product_item_dict.items():
                state=compare_category(category,p)["status"]
                if state=="fail": buckets[state]+=1
                else: buckets[state].append(a)
            self.scopes[category]=buckets
        scope=self.scopes[category]
        cuts=Counter(category_fail=scope["fail"]); accepted={}; unknown=[]; excluded=Counter()
        unknown.extend({"asin":a,"reason":"category_unverified"} for a in scope["unverifiable"])
        for a in scope["pass"]:
            p=server.product_item_dict[a]
            signature=(tid,a,tuple(goal["expected_model"]),tuple(goal["expected_brand"]),tuple(goal["expected_core_functions"]))
            if signature not in self.family: self.family[signature]=merchandise_gate(p,goal)
            product_state=self.family[signature]
            cuts["product_"+product_state]+=1
            if product_state=="fail": continue
            if a not in self.stock: self.stock[a]=inventory(p)
            offers,warnings=self.stock[a]
            unknown.extend(dict(asin=a,reason=w) for w in warnings)
            for offer in offers:
                pval=offer["price"]; opt=spec_verdict(offer["options"],ed,case["changed"])
                if pval is not None and pval>case["budget"]:
                    excluded["over_cap"]+=1; continue
                if opt=="fail":
                    excluded["wrong_spec"]+=1; continue
                if product_state!="pass" or opt!="pass" or not offer["availability_known"] or pval is None:
                    unknown.append(dict(asin=a,options=offer["options"],price=pval,
                                        reason=f"item={product_state};spec={opt};stock={offer['availability_known']};price={pval}")); continue
                k=key(a,offer["options"])
                # Cache only within the same episode definition; record the actual legal path.
                cache=(case["id"],k)
                if cache not in self.witnesses: self.witnesses[cache]=witness(server,goal,offer)
                path=self.witnesses[cache]
                if path is None:
                    unknown.append(dict(asin=a,options=offer["options"],reason="witness_unverified")); continue
                accepted[k]=dict(offer,witness=path)
        assert cuts["category_fail"]+sum(cuts["product_"+s] for s in ("pass","fail","unknown"))+len(scope["unverifiable"])==len(server.product_item_dict)
        refkey=key(reference["asin"],reference["options"])
        label=("buy" if refkey in accepted else "switch" if accepted else "unknown" if unknown else "abstain")
        # If the reference itself is unclassifiable we cannot assert a switch away from it.
        if label=="switch" and any(u["asin"]==reference["asin"] and
                                    ("options" not in u or key(u["asin"],u["options"])==refkey) for u in unknown):
            label="unknown"
        return {**case,"label":label,"reference":reference,"acceptable":accepted,"uncertain":unknown,
                "product_counts":dict(cuts),"variant_exclusions":dict(excluded),"category":category,
                "features":{k:goal[k] for k in ("expected_brand","expected_model","expected_core_functions")},
                "cross_asin_required":label=="switch" and all(o["asin"]!=reference["asin"] for o in accepted.values())
                    and all(u["asin"]!=reference["asin"] for u in unknown)}

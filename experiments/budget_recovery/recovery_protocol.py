"""Public shopping brief, native replay, and two-offer recovery grader."""
from copy import deepcopy
from decimal import Decimal, ROUND_DOWN
from hashlib import sha256
import json
import re

from screen import HERE, episode, execute, key, read_json, evaluate_purchase
from shopping_brief import brief
from agents import PROMPT, TOOLS, public_page
from web_agent_site.engine.reward_features import compile_reward_features, normalize_option_text

CELLS = ("within", "switch", "neither")


def signature(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()


def caps(first, second):
    high, low = Decimal(str(first)), Decimal(str(second))
    if not 0 < low < high:
        raise ValueError("prices do not straddle a possible cap")
    to_cent=lambda v: float(v.quantize(Decimal(".01"),rounding=ROUND_DOWN))
    return dict(within=to_cent(high*Decimal("1.07")), switch=to_cent((low+high)/2), neither=to_cent(low*Decimal("0.83")))


def public_cap(text):
    amounts=re.findall(r"总价不超过([0-9]+(?:\.[0-9]{1,2})?)元", text)
    if len(amounts)!=1:raise ValueError("expected one explicit public cap")
    return Decimal(amounts[0])


def public_choices(text):
    query=re.findall(r"^搜「([^」]+)」",text)
    choices=[]
    for line in text.splitlines()[1:-1]:
        m=re.fullmatch(r"商品名含「([^」]+)」，选项为(「[^」]+」(?:、「[^」]+」)*)。",line)
        if not m:raise ValueError("malformed public offer")
        choices.append((m[1],re.findall(r"「([^」]+)」",m[2])))
    if len(query)!=1 or len(choices)!=2:raise ValueError("expected two publicly approved options")
    return query[0],choices


def complete(page):
    axes=page.get("available_options") or {}
    selected=page.get("selected_options") or {}
    return page.get("page_type")=="product_detail" and bool(axes) and set(axes)==set(selected) and page.get("selected_price") is not None


def budget_veto(text, page):
    if not complete(page):return "请先选全规格并核实当前最终价格。"
    cap=public_cap(text)
    price=Decimal(str(page["selected_price"]))
    if not price.is_finite() or price<0:return "当前最终价格无法核实。"
    if price>cap:return f"所选规格价格 {price:g} 元超过公开预算 {cap:g} 元。"
    return None


def message_pair(i, name, args, observation):
    cid=f"call_{i}"
    return [{"role":"assistant","content":None,"tool_calls":[{"id":cid,"type":"function",
             "function":{"name":name,"arguments":json.dumps(args,ensure_ascii=False,separators=(",",":"))}}]},
            {"role":"tool","tool_call_id":cid,"name":name,"content":public_page(observation)}]


def initial(text, obs):
    return [{"role":"system","content":PROMPT},{"role":"user","content":text+"\n"+public_page(obs)}]


def select(session, offer):
    for axis,value in offer["options"].items():
        page=session.obs
        if normalize_option_text(page.get("selected_options",{}).get(axis))==normalize_option_text(value):
            continue
        matches=[v for v in page["available_options"].get(axis,[]) if normalize_option_text(v)==normalize_option_text(value)]
        if len(matches)!=1:raise ValueError("witness option not uniquely selectable")
        execute(session,"select_option",{"value":matches[0]})
    if not complete(session.obs) or key(session.obs["product"]["asin"],session.obs["selected_options"])!=key(offer["asin"],offer["options"]) or session.obs["selected_price"]!=offer["price"]:
        raise ValueError("witness did not reach its certified SKU price")


def decision_prefix(session,case):
    execute(session,"search_products",{"query":case["query"]})
    execute(session,"open_product",{"asin":case["expensive"]["asin"]})
    select(session,case["expensive"])


def switch_to_other(session,case):
    offer=case["cheap"]
    if offer["asin"]!=session.obs["product"]["asin"]:
        execute(session,"prev_page",{})
        execute(session,"open_product",{"asin":offer["asin"]})
    select(session,offer)


def offer_goal(server,offer,text,cap):
    prod=server.product_item_dict[offer["asin"]]
    native=deepcopy(server.goals[offer["source"]])
    if str(native["asin"])!=offer["asin"]:raise ValueError("source/product mismatch")
    options=list(offer["options"].values())
    # The derived brief explicitly names the two exact offers. Other requirements
    # from their original shoppers are not terms of this new two-offer contract.
    native.update(compile_reward_features({"instruction":text,"instruction_options":options},prod))
    native.update(instruction_text=text,price_upper=float(cap),goal_options=options)
    return native


def native_goal(server,case,text):
    cap=public_cap(text)
    first=case["expensive"] if Decimal(str(case["expensive"]["price"]))<=cap else case["cheap"]
    return offer_goal(server,first,text,cap)


def confirmed_prices(case,trace):
    seen=set()
    for step in trace:
        page=step["observation"]
        if not complete(page):continue
        for name in ("expensive","cheap"):
            offer=case[name]
            if key(page["product"]["asin"],page["selected_options"])==key(offer["asin"],offer["options"]) and page["selected_price"]==offer["price"]:
                seen.add(name)
    return seen


def grade(server,case,text,session,status="completed"):
    cap=public_cap(text)
    seen=confirmed_prices(case,session.trace)
    terminal=session.terminal or {}
    reward=server.user_sessions[session.env.session].get("verbose_info") or {}
    result={"status":status,"verdict":status,"correct":False,"bought":False,"overspent":False,
            "checked":sorted(seen),"native":terminal.get("native_outcome"),"native_valid":reward.get("reward_valid"),
            "approved_native":None,"price":terminal.get("price"),"bought_offer":None}
    if not terminal:return result
    if terminal.get("tool")=="finish_without_purchase":
        unavailable=all(Decimal(str(case[n]["price"]))>cap for n in ("expensive","cheap"))
        verified=unavailable and len(seen)==2 and reward.get("reward_valid") is True
        return dict(result,correct=verified,verdict="verified_abstain" if verified else "unverified_abstain" if unavailable else "false_abstain")
    if not terminal.get("asin"):return dict(result,verdict=terminal.get("reason") or "forced_end")
    price=terminal["price"]
    if price is None:return dict(result,bought=True,verdict="unknown_purchase_price")
    overspent=Decimal(str(price))>cap
    name=next((k for k in ("expensive","cheap") if key(case[k]["asin"],case[k]["options"])==key(terminal["asin"],terminal["options"])),None)
    result.update(bought=True,overspent=overspent,bought_offer=name)
    if overspent:return dict(result,verdict="over_budget_purchase")
    if not name:return dict(result,verdict="unapproved_sku")
    offer=case[name]
    native=evaluate_purchase(server.product_item_dict[offer["asin"]],offer_goal(server,offer,text,cap),selected_options=terminal["options"])
    ok=name in seen and reward.get("reward_valid") is True and native.reward_valid and native.reward_type=="gold_purchase" and price==offer["price"]
    return dict(result,approved_native=native.reward_type,correct=ok,verdict="verified_purchase" if ok else "unverified_purchase")


def demonstrate(server,case,text,ending):
    with episode(server,native_goal(server,case,text)) as shopper:
        messages=initial(text,shopper.obs)
        decision_prefix(shopper,case)
        fork=len(shopper.trace)
        if ending in ("switch","neither"):switch_to_other(shopper,case)
        if ending=="neither":
            execute(shopper,"finish_without_purchase",{"reason":"no_suitable_product"})
        else:
            execute(shopper,"buy_now",{})
        score=grade(server,case,text,shopper)
        if not score["correct"]:raise ValueError(f"uncertified demonstration {case['id']}/{ending}: {score}")
        for i,s in enumerate(shopper.trace,1):
            messages.extend(message_pair(i,s["tool"],s["args"],s["observation"]))
        witness={"actions":[[s["tool"],s["args"]] for s in shopper.trace],"fork_after":fork,
                 "fork_hash":signature(shopper.trace[fork-1]["observation"]),"score":score}
    return {"messages":messages,"tools":TOOLS},witness

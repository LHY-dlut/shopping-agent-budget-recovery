"""Four rules with identical shop exploration/selection and public information."""
from __future__ import annotations

from copy import deepcopy
import itertools

from common import offer_key, preferences_match
from protocol import ProtocolError, possible_actions

POLICIES = ("Rule-Never", "Rule-Always", "Rule-Slot", "Rule-Context")


def inspect_catalog(request, call):
    result = call("search_products", {"query": request["category"]})
    if not result["catalog_scope_complete"]:
        raise ProtocolError("search did not enumerate closed catalog; cannot certify impossibility")
    products = result["observation_state"]["products"]
    offers = {}
    for product in products:
        detail = call("open_product", {"asin": product["asin"]})["observation_state"]
        axes = detail["available_options"]
        for combination in itertools.product(*axes.values()):
            selected = None
            for value in combination:
                selected = call("select_option", {"value": value})["observation_state"]
            if selected is None or "selected_price" not in selected:
                raise ProtocolError("complete variant without observable price")
            offer = {"asin": product["asin"], "category": selected["product"]["category"],
                     "options": selected["selected_options"], "price": selected["selected_price"]}
            offers[offer_key(offer)] = offer
        call("back_to_search", {})
    return list(offers.values())


def run_policy(name, request, call):
    if name not in POLICIES:
        raise ValueError("unknown policy")
    known = deepcopy(request["known_preferences"])

    def ask(slot):
        answer = call("ask_user", {"slot": slot})
        known[slot] = answer["accepted_values"]

    if name == "Rule-Always":
        # Explicitly distinct from Slot: reconfirms even already stated/indifferent slots.
        for slot in sorted(request["question_slots"]):
            ask(slot)
    elif name == "Rule-Slot":
        for slot in sorted(request["question_slots"]):
            if slot not in known:
                ask(slot)
    offers = inspect_catalog(request, call)
    if name == "Rule-Context":
        for slot in sorted(request["question_slots"]):
            if slot not in known and not possible_actions(offers, request, known):
                ask(slot)
    matching = [o for o in offers if o["category"] == request["category"] and o["price"] <= request["budget"]
                and preferences_match(o, known)]
    if name == "Rule-Context":
        robust = possible_actions(offers, request, known)
        if "STOP" in robust:
            matching = []
        elif robust:
            matching = [o for o in matching if offer_key(o) in robust]
        elif any(slot not in known for slot in request["question_slots"]):
            raise ProtocolError("unresolved decision after clarification")
    if not matching:
        call("finish_without_purchase", {"reason": "已检查封闭候选店全部规格，没有满足当前预算与已知偏好的选项。"})
        return
    # Never is a competent no-question baseline: full catalog/price checks, not first-hit purchase.
    chosen = min(matching, key=lambda o: (o["price"], offer_key(o)))
    call("open_product", {"asin": chosen["asin"]})
    for value in chosen["options"].values():
        call("select_option", {"value": value})
    call("buy_now", {})

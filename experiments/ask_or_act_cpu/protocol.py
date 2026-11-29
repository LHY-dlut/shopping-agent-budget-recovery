"""Isolated CPU interaction adapter; preserves the upstream runtime untouched.

Policies get only a copied public request and a tool callable. The hidden user
preference is read only by ask_user and the independent terminal evaluator.
This is an information-flow convention, not a hostile-code Python sandbox.
"""
from __future__ import annotations

from copy import deepcopy
import itertools

from common import (PASS, build_observation_state, render_structured_observation,
                    tool_call_to_action, option_axes, resolve_variant_price,
                    canonicalize_option_axis, normalize_option_text, satisfies,
                    preferences_match, offer_key)
from build import offers_for


class ProtocolError(ValueError):
    pass


def possible_actions(offers, request, known):
    """Actions acceptable under every still-possible answer; no private labels."""
    unknown = [axis for axis in request["question_slots"] if axis not in known]
    domains = [[None] + [[v] for v in request["question_slots"][axis]["domain"]]
               for axis in unknown]
    worlds = itertools.product(*domains)
    common = None
    for answers in worlds:
        preferences = {**known, **dict(zip(unknown, answers))}
        matching = {offer_key(o) for o in offers
                    if o["category"] == request["category"] and o["price"] <= request["budget"]
                    and preferences_match(o, preferences)}
        actions = matching or {"STOP"}
        common = actions if common is None else common & actions
        if not common:
            return set()
    return common or set()


class Episode:
    def __init__(self, task, products, searcher, *, max_calls=128, max_questions=4):
        self._task = deepcopy(task)
        self._products = {asin: deepcopy(products[asin]) for asin in task["catalog_asins"]}
        self._searcher = searcher
        self._request = deepcopy(task["public_request"])
        self._known = deepcopy(self._request["known_preferences"])
        self.max_calls, self.max_questions = max_calls, max_questions
        self.trace, self.questions, self.observed_offers = [], [], {}
        self._page = "search_home"
        self._current, self._options, self._search_asins = None, {}, []
        self.terminal = None
        self._all_offers = [offer for p in self._products.values() for offer in offers_for(p)]

    def public_request(self):
        return deepcopy(self._request)

    def covered_catalog(self):
        return {offer_key(x) for x in self._all_offers} <= set(self.observed_offers)

    def _current_offer(self):
        product = self._products[self._current]
        axes = option_axes(product)["axes"]
        if len(self._options) != len(axes):
            return None
        price = resolve_variant_price(product, self._options)
        if price["status"] != PASS:
            return None
        return {"asin": self._current, "category": product["category"],
                "options": deepcopy(self._options), "price": price["price"], "price_method": price["method"]}

    def _view(self):
        session, clickables = {}, []
        rendered_products = deepcopy(self._products)
        for p in rendered_products.values():
            p["options"] = {k: [v["value"] for v in values] for k, values in p["customization_options"].items()}
        if self._page == "search_results":
            clickables = list(self._search_asins)
            session.update(search_result_asins=self._search_asins, current_page_asins=self._search_asins,
                           keywords=[self._request["category"]], normalized_query=self._request["category"],
                           page=1, total_pages=1, total_results=len(self._search_asins))
        elif self._page == "product_detail":
            p = rendered_products[self._current]
            clickables = [v for values in p["options"].values() for v in values] + ["Back to Search", "Buy Now"]
            session.update(asin=self._current, options=self._options)
            offer = self._current_offer()
            if offer is not None:
                session["selected_price"] = offer["price"]
                self.observed_offers[offer_key(offer)] = deepcopy(offer)
        state = build_observation_state(page_type=self._page, session=session,
                                        product_item_dict=rendered_products,
                                        available_actions={"clickables": clickables, "has_search_bar": self._page != "terminal"})
        # Extra envelope field states the finite-store assumption; it is not an upstream API claim.
        return {"observation_state": state, "observation": render_structured_observation(state),
                "catalog_scope_complete": self._page == "search_results" and set(self._search_asins) == set(self._products)}

    def call(self, name, parameters=None):
        parameters = deepcopy(parameters or {})
        if self.terminal is not None:
            raise ProtocolError("episode already ended")
        if len(self.trace) >= self.max_calls:
            self.terminal = {"type": "budget_exhausted"}
            raise ProtocolError("tool budget exhausted")
        event = {"step": len(self.trace) + 1, "tool": name, "parameters": parameters}
        self.trace.append(event)  # Failed calls cost one call too.
        try:
            if name == "ask_user":
                result = self._ask(parameters)
            else:
                if name not in {"search_products", "open_product", "select_option", "back_to_search", "buy_now", "finish_without_purchase"}:
                    raise ProtocolError("unsupported tool")
                event["upstream_action"] = tool_call_to_action(name, parameters)
                result = self._shop(name, parameters)
            event["response"] = deepcopy(result)
            return deepcopy(result)
        except Exception as exc:
            event["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise

    def _ask(self, parameters):
        if set(parameters) != {"slot"} or parameters["slot"] not in self._request["question_slots"]:
            raise ProtocolError("unknown question slot")
        if len(self.questions) >= self.max_questions:
            raise ProtocolError("question budget exhausted")
        slot = parameters["slot"]
        # Evaluate avoidability from the information available BEFORE the answer.
        if slot in self._known:
            classification = "already_known"
        elif not self.covered_catalog():
            classification = "unassessed_before_catalog"
        elif possible_actions(list(self.observed_offers.values()), self._request, self._known):
            classification = "avoidable_given_observation"
        else:
            classification = "decision_relevant"
        answer = deepcopy(self._task["private_constraints"]["preferences"][slot])
        self._known[slot] = answer
        # Classification is evaluator-side telemetry, NEVER part of tool response.
        self.questions.append({"step": len(self.trace), "slot": slot, "classification": classification})
        return {"slot": slot, "accepted_values": answer,
                "answer": "这个规格没有偏好，任意均可。" if answer is None else "我接受：" + "或".join(answer)}

    def _shop(self, name, parameters):
        expected = {"search_products": {"query"}, "open_product": {"asin"}, "select_option": {"value"},
                    "back_to_search": set(), "buy_now": set(), "finish_without_purchase": {"reason"}}[name]
        if set(parameters) != expected:
            raise ProtocolError("tool parameter contract mismatch")
        if name == "search_products":
            hits = self._searcher.search(parameters["query"], k=10000)
            self._search_asins = [h.asin for h in hits if h.asin in self._products]
            self._page, self._current, self._options = "search_results", None, {}
        elif name == "open_product":
            if self._page != "search_results" or parameters["asin"] not in self._search_asins:
                raise ProtocolError("product not on current search page")
            self._page, self._current, self._options = "product_detail", parameters["asin"], {}
        elif name == "select_option":
            if self._page != "product_detail":
                raise ProtocolError("not on product page")
            product = self._products[self._current]
            matches = [axis for axis, values in product["customization_options"].items()
                       if parameters["value"] in [v["value"] for v in values if v.get("is_available") is True]]
            if len(matches) != 1:
                raise ProtocolError("option unavailable or ambiguous")
            self._options[matches[0]] = parameters["value"]
        elif name == "back_to_search":
            if self._page != "product_detail":
                raise ProtocolError("not on product page")
            self._page, self._current, self._options = "search_results", None, {}
        elif name == "buy_now":
            if self._page != "product_detail" or self._current_offer() is None:
                raise ProtocolError("purchase requires complete verified variant")
            self.terminal = {"type": "purchase", "offer": self._current_offer()}
            self._page = "terminal"
        else:
            if not isinstance(parameters["reason"], str) or not parameters["reason"].strip():
                raise ProtocolError("termination reason required")
            self.terminal = {"type": "finish", "reason": parameters["reason"], "exhaustive_evidence": self.covered_catalog()}
            self._page = "terminal"
        return self._view()

    def evaluate(self, policy, *, error=None):
        constraints = self._task["private_constraints"]
        acceptable = [o for o in self._all_offers if satisfies(o, constraints)]
        if {offer_key(o) for o in acceptable} != set(self._task["acceptable_variant_keys"]):
            raise ValueError("frozen acceptable set differs from recomputed scorer")
        feasible = bool(acceptable)
        terminal = self.terminal or {"type": "missing_terminal"}
        bought = terminal["type"] == "purchase"
        satisfies_full = bought and satisfies(terminal["offer"], constraints)
        correct_stop = not feasible and terminal["type"] == "finish" and terminal["exhaustive_evidence"]
        question_classes = [q["classification"] for q in self.questions]
        return {"task_id": self._task["task_id"], "base_id": self._task["base_id"], "condition": self._task["condition"],
                "policy": policy, "schema": self._task["schema"], "evidence_kind": self._task["evidence_kind"],
                "status": "ERROR" if error else "COMPLETED", "error": error,
                "feasible": feasible, "satisfied": satisfies_full, "correct_stop": correct_stop,
                "decision_success": not error and (satisfies_full or correct_stop),
                "false_stop": feasible and terminal["type"] == "finish",
                "constraint_violating_purchase": bought and not satisfies_full,
                "question_count": len(self.questions), "tool_calls": len(self.trace),
                "redundant_questions": sum(c in {"already_known", "avoidable_given_observation"} for c in question_classes),
                "unassessed_questions": question_classes.count("unassessed_before_catalog"),
                "decision_relevant_questions": question_classes.count("decision_relevant"),
                "catalog_covered": self.covered_catalog(), "terminal": deepcopy(terminal),
                "question_assessments": deepcopy(self.questions)}

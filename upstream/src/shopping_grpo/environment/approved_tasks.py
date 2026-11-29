"""Versioned approved-SKU tasks and private training rewards over ShopSimulator v2.1."""
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import re

REGISTRY_VERSION = "approved-recovery-registry-v1"
REWARD_VERSION = "approved-recovery-reward-v1"
REWARDS = {
    "approved_purchase": 1.0,
    "verified_stop": 0.8,
    "unverified_stop": -0.2,
    "false_stop": -0.5,
    "over_budget_purchase": -1.0,
    "unapproved_sku": -0.9,
    "incomplete_purchase": -0.8,
    "policy_failure": -0.7,
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sku_key(asin, options):
    from web_agent_site.engine.reward_features import canonicalize_option_axis, normalize_option_text
    return str(asin), tuple(sorted((canonicalize_option_axis(k), normalize_option_text(v)) for k, v in options.items()))


def declared_cap(text):
    values = re.findall(r"总价不超过(\d+(?:\.\d{1,2})?)元", text)
    if len(values) != 1 or Decimal(values[0]) <= 0:
        raise ValueError("approved task needs exactly one positive public budget")
    return Decimal(values[0])


def load_registry_document(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != REGISTRY_VERSION or not isinstance(document.get("tasks"), list):
        raise ValueError("invalid approved-task registry")
    count = document.get("native_task_count")
    if type(count) is not int or count < 1:
        raise ValueError("invalid native task count")
    ids, cases = set(), set()
    source_splits = {}
    for offset, task in enumerate(document["tasks"]):
        if type(task.get("task_id")) is not int or task["task_id"] != count + offset or task["task_id"] in ids:
            raise ValueError("registry IDs must be a unique contiguous extension")
        ids.add(task["task_id"])
        if task.get("case_id") in cases or not isinstance(task.get("case_id"), str) or not task["case_id"].strip():
            raise ValueError("duplicate or missing registry case")
        cases.add(task["case_id"])
        if task.get("split") not in {"train", "validation", "development"}:
            raise ValueError("invalid registry split")
        sources = task.get("source_task_ids")
        if (not isinstance(sources, list) or not sources or len(sources) != len(set(sources))
                or any(type(i) is not int or not 0 <= i < count for i in sources)):
            raise ValueError("invalid registry source IDs")
        for source in sources:
            if source in source_splits and source_splits[source] != task["split"]:
                raise ValueError("registry source appears across splits")
            source_splits[source] = task["split"]
        if not isinstance(task.get("instruction"), str):
            raise ValueError("approved task instruction must be public text")
        cap = declared_cap(task["instruction"])
        if cap != Decimal(str(task.get("budget"))):
            raise ValueError("public and private budget differ")
        offers = task.get("approved_offers")
        if not isinstance(offers, list) or len(offers) != 2:
            raise ValueError("exactly two approved complete SKUs are required")
        keys = set()
        for offer in offers:
            if (not isinstance(offer.get("options"), dict) or offer.get("source_task_id") not in sources
                    or not offer.get("asin") or not isinstance(offer.get("title_snippet"), str) or not offer["title_snippet"].strip()):
                raise ValueError("invalid approved offer")
            if not all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in offer["options"].items()):
                raise ValueError("approved options must be nonempty strings")
            price = offer.get("price")
            if isinstance(price, bool) or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
                raise ValueError("invalid approved final price")
            if offer["title_snippet"] not in task["instruction"] or any(v not in task["instruction"] for v in offer["options"].values()):
                raise ValueError("approved offers are not explicitly present in the public brief")
            identity = (str(offer["asin"]), tuple(sorted(offer["options"].items())))
            if identity in keys:
                raise ValueError("duplicate approved SKU")
            keys.add(identity)
    return document


def register_tasks(server, path, catalog_path):
    """Validate the complete registry before extending the shared immutable goal list."""
    sha = digest(path)
    prior = getattr(server, "approved_task_registry", None)
    if prior is not None:
        if prior["sha256"] != sha:
            raise ValueError("another task registry is already installed")
        return prior
    document = load_registry_document(path)
    if digest(catalog_path) != document.get("catalog_json_sha256"):
        raise ValueError("approved registry catalog fingerprint mismatch")
    if len(server.goals) != document["native_task_count"]:
        raise ValueError("native catalog/goal count differs from registry")
    from web_agent_site.engine.reward_features import compile_reward_features, normalize_option_text
    from web_agent_site.engine.variant_price import resolve_variant_price
    additions = []
    tasks = {}
    for task in document["tasks"]:
        for offer in task["approved_offers"]:
            product = server.product_item_dict.get(offer["asin"])
            if product is None or str(server.goals[offer["source_task_id"]]["asin"]) != offer["asin"]:
                raise ValueError("approved source/product mismatch")
            if offer["title_snippet"] not in product["title"]:
                raise ValueError("approved title differs from catalog")
            axes = product.get("customization_options") or {}
            if set(offer["options"]) != set(axes):
                raise ValueError("approved SKU is incomplete")
            for axis, value in offer["options"].items():
                matches = [v for v in axes[axis] if normalize_option_text(v.get("value")) == normalize_option_text(value)]
                if len(matches) != 1 or matches[0].get("is_available") is not True:
                    raise ValueError("approved stock is unavailable or ambiguous")
            resolved = resolve_variant_price(product, offer["options"])
            if resolved["status"] != "pass" or resolved["price"] != offer["price"]:
                raise ValueError("approved final price differs from catalog")
        cap = declared_cap(task["instruction"])
        allowed = [o for o in task["approved_offers"] if Decimal(str(o["price"])) <= cap]
        reference = (allowed or task["approved_offers"])[0]
        goal = deepcopy(server.goals[reference["source_task_id"]])
        product = server.product_item_dict[reference["asin"]]
        options = list(reference["options"].values())
        goal.update(compile_reward_features({"instruction": task["instruction"], "instruction_options": options}, product))
        goal.update(instruction_text=task["instruction"], instruction_simple=task["instruction"],
                    price_upper=float(cap), goal_options=options, user_persona=None)
        additions.append(goal)
        tasks[task["task_id"]] = deepcopy(task)
    registry = {"sha256": sha, "version": REGISTRY_VERSION, "native_task_count": document["native_task_count"], "tasks": tasks}
    server.goals.extend(additions)
    server.approved_task_registry = registry
    return registry


def task_contract(registry, task):
    return {"version": REWARD_VERSION, "registry_sha256": registry["sha256"],
            "task_id": task["task_id"], "case_id": task["case_id"]}


def validate_contract(contract, expected_registry=None):
    if (not isinstance(contract, dict) or contract.get("version") != REWARD_VERSION
            or not re.fullmatch("[0-9a-f]{64}", str(contract.get("registry_sha256", "")))
            or type(contract.get("task_id")) is not int or not isinstance(contract.get("case_id"), str)):
        raise ValueError("invalid approved reward contract")
    if expected_registry is not None and contract["registry_sha256"] != expected_registry:
        raise ValueError("task registry differs from planned registry")
    return dict(contract)


def validate_reward(detail, contract):
    if not isinstance(detail, dict) or any(detail.get(k) != v for k, v in contract.items()):
        raise ValueError("training reward belongs to another task")
    kind = detail.get("kind")
    if kind not in REWARDS or detail.get("value") != REWARDS[kind] or detail.get("valid") is not True:
        raise ValueError("invalid approved reward outcome/value")
    if detail.get("purchase_success") is not (kind == "approved_purchase"):
        raise ValueError("inconsistent approved purchase flag")
    return dict(detail)


class ApprovedEpisode:
    """Private per-slot evidence, reset atomically for every leased episode."""
    def __init__(self, registry, task):
        self.contract = task_contract(registry, task)
        self.task = task
        self.checked = set()

    def observe(self, observation):
        if observation.get("page_type") != "product_detail":
            return
        options = observation.get("selected_options") or {}
        axes = observation.get("available_options") or {}
        if not axes or set(options) != set(axes) or observation.get("selected_price") is None:
            return
        asin = (observation.get("product") or {}).get("asin")
        for i, offer in enumerate(self.task["approved_offers"]):
            if (sku_key(asin, options) == sku_key(offer["asin"], offer["options"])
                    and observation["selected_price"] == offer["price"]):
                self.checked.add(i)

    def settle(self, result, before):
        self.observe(before)
        self.observe(result["observation_state"])
        cap = declared_cap(self.task["instruction"])
        purchase = result.get("purchase") or {}
        if purchase.get("asin"):
            price = purchase.get("price")
            if not isinstance(price, (int, float)) or not math.isfinite(price):
                kind = "incomplete_purchase"
            elif Decimal(str(price)) > cap:
                kind = "over_budget_purchase"
            else:
                matches = [i for i, o in enumerate(self.task["approved_offers"])
                           if sku_key(purchase["asin"], purchase.get("options") or {}) == sku_key(o["asin"], o["options"])]
                if not matches:
                    kind = "unapproved_sku"
                elif matches[0] not in self.checked or price != self.task["approved_offers"][matches[0]]["price"]:
                    kind = "incomplete_purchase"
                else:
                    kind = "approved_purchase"
        elif result.get("termination_reason") in {"early_abstain", "graceful_stop"}:
            infeasible = all(Decimal(str(o["price"])) > cap for o in self.task["approved_offers"])
            kind = "false_stop" if not infeasible else "verified_stop" if len(self.checked) == 2 else "unverified_stop"
        else:
            kind = "policy_failure"
        return {**self.contract, "kind": kind, "value": REWARDS[kind], "valid": True,
                "purchase_success": kind == "approved_purchase", "checked_skus": len(self.checked),
                "native_reward": result["reward"]}

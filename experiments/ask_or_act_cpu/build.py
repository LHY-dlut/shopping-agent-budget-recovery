"""Freeze train-only, catalog-grounded *synthetic* clarification cases."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import gzip
import itertools
import math
from pathlib import Path
import random

from common import (HERE, UPSTREAM, SCHEMA, EVIDENCE, PASS, canonical_json, digest_json,
                    file_hash, read_json, read_jsonl, write_json, write_jsonl,
                    option_axes, resolve_variant_price, normalize_option_text, satisfies, offer_key)

PRODUCT_PATH = "environments/ShopSimulator/shop_env/data/fine_items_eval_train_all.json.gz"
INPUT_PATHS = (PRODUCT_PATH, "data/sft_pure_v4/all.jsonl", "data/sft_curriculum/manifest.json",
               "data/development/manifest.json", "data/evaluation/tasks.jsonl")
BINDING_PATHS = (
    "src/shopping_grpo/environment/observation.py", "src/shopping_grpo/environment/tools.py",
    "environments/ShopSimulator/shop_env/web_agent_site/engine/observation.py",
    "environments/ShopSimulator/shop_env/web_agent_site/engine/variant_price.py",
    "environments/ShopSimulator/shop_env/web_agent_site/engine/comparators.py",
    "environments/ShopSimulator/shop_env/web_agent_site/engine/reward_features.py",
    "environments/ShopSimulator/shop_env/web_agent_site/engine/search.py",
)
REJECT_MARKERS = ("勿拍", "勿下单", "咨询", "定制", "补差", "差价", "邮费", "运费", "必看",
                  "备注", "随机", "赠", "瑕疵", "破损", "无货", "预定", "预售", "订金", "定金", "质保", "教程",
                  "须知", "押金", "请认真看")
EXCLUDED_CATEGORIES = ("药", "医疗", "保健", "按摩", "婴童营养", "成人", "打火机", "饲料")


def project_product(product):
    """Copy only shopping facts; never copy instructions, personas or target labels."""
    result = {k: deepcopy(product.get(k)) for k in
              ("asin", "title", "category", "shop_name", "attribute", "pricing")}
    result["customization_options"] = {
        k: [{field: v.get(field) for field in ("value", "price", "is_available")}
            for v in values] for k, values in product["customization_options"].items()}
    if product.get("variant_combinations"):
        result["variant_combinations"] = deepcopy(product["variant_combinations"])
    return result


def offers_for(product):
    """Enumerate only complete, available variants with upstream-resolved prices."""
    indexed = option_axes(product)
    if indexed["collisions"]:
        raise ValueError("ambiguous option axes")
    axes = list(indexed["axes"].values())
    results = []
    for values in itertools.product(*(list(a["values"].values()) for a in axes)):
        options = {a["source_axis"]: v["value"] for a, v in zip(axes, values)}
        price = resolve_variant_price(product, options)
        if price["status"] != PASS or price["price"] <= 0:
            raise ValueError("unverifiable or nonpositive variant price")
        results.append({"asin": str(product["asin"]), "category": product["category"],
                        "options": options, "price": price["price"], "price_method": price["method"]})
    return results


def eligible(product):
    if product.get("tag") != "train":
        raise ValueError("original_catalog_tag_not_train")
    if any(x in product.get("category", "") for x in EXCLUDED_CATEGORIES):
        raise ValueError("outside_consumer_prototype_scope")
    axes = option_axes(product)
    if axes["collisions"] or not 1 <= len(axes["axes"]) <= 2:
        raise ValueError("axis_count_or_collision")
    raw_values = [v for values in product.get("customization_options", {}).values() for v in values]
    if any(v.get("is_available") is not True for v in raw_values):
        raise ValueError("availability_not_explicit")
    strings = [str(v.get("value", "")) for v in raw_values]
    if any(not x or len(x) > 32 or any(marker in x for marker in REJECT_MARKERS) for x in strings):
        raise ValueError("ambiguous_option_text")
    if len({normalize_option_text(x) for x in strings}) != len(strings):
        raise ValueError("ambiguous_select_option_value")
    count = math.prod(len(a["values"]) for a in axes["axes"].values())
    if not 2 <= count <= 20:
        raise ValueError("variant_count")
    projected = project_product(product)
    offers = offers_for(projected)
    focus = find_focus([projected], offers)
    if focus is None:
        raise ValueError("no_preference_price_contrast")
    return projected, offers


def find_focus(products, offers):
    """Find two actual option values with different minimum purchasable prices."""
    common = set.intersection(*(set(option_axes(p)["axes"]) for p in products))
    for axis in sorted(common):
        prices = {}
        for offer in offers:
            value = next((v for k, v in offer["options"].items()
                          if k == option_axes(next(p for p in products if str(p["asin"]) == offer["asin"]))["axes"][axis]["source_axis"]), None)
            if value is not None:
                prices[value] = min(prices.get(value, math.inf), offer["price"])
        ordered = sorted(prices, key=lambda v: (prices[v], v))
        if len(ordered) > 1 and prices[ordered[-1]] - prices[ordered[0]] >= .02:
            return axis, ordered[0], ordered[-1], prices
    return None


def build_dataset(output, *, count=24, seed=20261028, upstream=UPSTREAM):
    output, upstream = Path(output), Path(upstream)
    if output.exists():
        raise FileExistsError(f"Refuse to overwrite frozen dataset: {output}")
    if not 20 <= count <= 30:
        raise ValueError("prototype requires 20–30 distinct base task IDs")
    manifest = read_json(upstream / "data/sft_curriculum/manifest.json")
    train = {i for b in manifest["buckets"].values() for i in b["train_task_ids"]}
    dev = {i for b in manifest["buckets"].values() for i in b["validation_task_ids"]}
    final = {int(r["task_id"]) for r in read_jsonl(upstream / "data/evaluation/tasks.jsonl")}
    if train & (dev | final):
        raise ValueError("source train/dev/Final overlap")
    rows = {int(r["task_id"]): r for r in read_jsonl(upstream / "data/sft_pure_v4/all.jsonl")}
    with gzip.open(upstream / PRODUCT_PATH, "rt", encoding="utf-8") as handle:
        import json
        source_products = json.load(handle)
    pool, excluded = {}, Counter()
    for tid in sorted(train):
        product, row = source_products[tid], rows[tid]
        user = next(m["content"] for m in row["messages"] if m["role"] == "user")
        if user.removeprefix("Instruction: ").strip() not in {x["instruction"].strip() for x in product["instructions"]}:
            raise ValueError(f"task ID to product mapping differs: {tid}")
        try:
            projected, offers = eligible(product)
        except ValueError as exc:
            excluded[str(exc)] += 1
            continue
        pool[tid] = (projected, offers)
    review = read_json(HERE / "selection_review.json")
    reviewed_ids = review["source_task_ids"]
    if len(reviewed_ids) != len(set(reviewed_ids)) or any(i not in pool for i in reviewed_ids):
        raise ValueError("reviewed task no longer passes source eligibility")
    shuffled = list(reviewed_ids)
    random.Random(seed).shuffle(shuffled)
    selected = shuffled[:count]
    if len(selected) != count:
        raise ValueError(f"insufficient diverse eligible products: {len(selected)}")
    tasks, facts, sources, bases = [], {}, {}, []
    used_scopes = set()
    for tid in selected:
        primary = pool[tid][0]
        # A second real training product, when available, permits cross-ASIN acceptance.
        comparison_group = next((g for g in review["comparison_groups"] if tid in g), [tid])
        alternatives = sorted(i for i in comparison_group if i != tid and pool[i][0]["category"] == primary["category"])
        pair = [tid]
        for other in alternatives:
            trial = [pool[i][0] for i in (tid, other)]
            if tuple(sorted((tid, other))) not in used_scopes and find_focus(trial, sum((pool[i][1] for i in (tid, other)), [])) is not None:
                pair.append(other)
                break
        used_scopes.add(tuple(sorted(pair)))
        products = [pool[i][0] for i in pair]
        offers = sum((pool[i][1] for i in pair), [])
        axis, a, b, minimums = find_focus(products, offers)
        slots = {}
        for product in products:
            for canonical, values in option_axes(product)["axes"].items():
                slot = slots.setdefault(canonical, {"label": values["source_axis"] + "（按原商品规格选项含义）", "domain": []})
                slot["domain"] = sorted(set(slot["domain"]) | {v["value"] for v in values["values"].values()})
        known = {key: None for key in slots if key != axis}
        high = math.ceil(max(o["price"] for o in offers) * 100) / 100
        low = round(min(o["price"] for o in offers) - .01, 2)
        limited = round((minimums[a] + minimums[b]) / 2, 2)
        variants = (
            ("complete", high, {**known, axis: [a]}, {**known, axis: [a]}),
            ("indifferent", high, {**known, axis: None}, {**known, axis: None}),
            ("hidden_a", high, known, {**known, axis: [a]}),
            ("hidden_b", high, known, {**known, axis: [b]}),
            ("public_impossible", low, known, {**known, axis: [a]}),
            ("limited_a", limited, known, {**known, axis: [a]}),
            ("limited_b", limited, known, {**known, axis: [b]}),
        )
        for condition, budget, visible, private in variants:
            specification = "；".join(f"{slots[k]['label']}：{'任意均可' if v is None else '或'.join(v)}" for k, v in visible.items())
            request = {
                "user_text": f"在本任务封闭候选店选购{review['intent_by_task'][str(tid)]}，硬预算{budget:g}元。不限品牌款式。{specification}。未说明的规格偏好可向我询问。",
                "product_intent": review["intent_by_task"][str(tid)],
                "category": primary["category"], "budget": budget,
                "known_preferences": deepcopy(visible), "question_slots": deepcopy(slots),
                "catalog_contract": "closed_candidate_store; search returns all scoped products; preferences are menu values or any",
            }
            constraints = {"category": primary["category"], "budget": budget, "preferences": deepcopy(private)}
            acceptable = [offer_key(o) for o in offers if satisfies(o, constraints)]
            expected_feasible = condition not in {"public_impossible", "limited_b"}
            if bool(acceptable) != expected_feasible:
                raise ValueError(f"incorrect task feasibility: {tid}/{condition}")
            tasks.append({"task_id": f"aoa-{tid}-{condition}", "base_id": str(tid), "condition": condition,
                          "schema": SCHEMA, "evidence_kind": EVIDENCE,
                          "catalog_asins": sorted(str(p["asin"]) for p in products),
                          "public_request": request, "private_constraints": constraints,
                          "acceptable_variant_keys": acceptable,
                          "public_fingerprint": digest_json([request, sorted(str(p["asin"]) for p in products)])})
        bases.append({"base_id": str(tid), "source_task_ids": pair, "focus_axis": axis,
                      "answer_a": a, "answer_b": b, "category": primary["category"],
                      "original_request": next(m["content"] for m in rows[tid]["messages"] if m["role"] == "user"),
                      "construction": "new synthetic request grounded in original catalog; original full intent not preserved"})
        for i, product in zip(pair, products):
            facts[str(product["asin"])] = product
            sources[str(product["asin"])] = {"source_task_id": i, "original_tag": "train",
                                            "source_product_sha256": digest_json(source_products[i]),
                                            "projected_facts_sha256": digest_json(product)}
    output.mkdir(parents=True)
    write_json(output / "products.json", facts)
    write_jsonl(output / "tasks.private.jsonl", tasks)
    write_json(output / "bases.json", bases)
    record = {"schema": SCHEMA, "evidence_kind": EVIDENCE, "seed": seed, "status": "PREPARED",
              "base_count": count, "episode_count": len(tasks), "source_split": "SFT_train AND original_catalog_train",
              "selection": "manually reviewed real goods; seeded order; unique catalog scopes; no selection based on policy outcomes",
              "selection_review_sha256": file_hash(HERE / "selection_review.json"),
              "generator_sha256": {p.name: file_hash(p) for p in (HERE / "build.py", HERE / "common.py")},
              "eligible_source_count": len(pool), "excluded_source_counts": dict(excluded),
              "base_ids": [str(i) for i in selected], "task_ids": [t["task_id"] for t in tasks],
              "source_products": sources, "dev_overlap": [], "final_overlap": [],
              "input_sha256": {path: file_hash(upstream / path) for path in INPUT_PATHS},
              "binding_sha256": {path: file_hash(upstream / path) for path in BINDING_PATHS},
              "files_sha256": {name: file_hash(output / name) for name in ("products.json", "tasks.private.jsonl", "bases.json")},
              "limits": ["synthetic menu-based preferences", "closed small catalog", "structured request available to every rule",
                         "no natural-language parsing test", "not held-out evaluation", "not original Reward v3 or Final-200",
                         "model/tokenizer/GPU/SFT/GRPO all NOT_RUN"]}
    write_json(output / "manifest.json", record)
    return record

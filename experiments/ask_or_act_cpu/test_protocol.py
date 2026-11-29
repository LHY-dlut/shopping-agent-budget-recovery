"""Semantic regressions. Fixtures are not mixed into the catalog-derived run."""
from copy import deepcopy
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import socket
import unittest
import uuid

from common import (HERE, SCHEMA, EVIDENCE, build_index, MultiFieldBM25Searcher,
                    digest_json, offer_key, offline_only, write_json, read_json)
from build import build_dataset, offers_for, eligible
from protocol import Episode, ProtocolError, possible_actions
from policies import run_policy
from run import aggregate, validate_dataset


@contextmanager
def workspace_temp(prefix="fixture "):
    # Python 3.14 TemporaryDirectory's Windows 0700 ACL excludes this sandbox
    # token. Inherit workspace ACLs instead; validate the exact cleanup target.
    parent = (HERE / "checks/tmp").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / (prefix + uuid.uuid4().hex)
    target.mkdir()
    try:
        yield target
    finally:
        resolved = target.resolve()
        if resolved.parent != parent or not resolved.is_relative_to(HERE.resolve()):
            raise RuntimeError("refuse cleanup outside prototype workspace")
        shutil.rmtree(resolved)


def product(asin, red=10, blue=20):
    return {"asin": asin, "title": "收纳盒", "category": "生活用品›收纳盒", "shop_name": "fixture",
            "attribute": [], "pricing": [red, blue], "tag": "train",
            "customization_options": {"颜色": [
                {"value": "红色", "price": red, "is_available": True},
                {"value": "蓝色", "price": blue, "is_available": True}]}}


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.offline = offline_only()
        self.offline.__enter__()
        self.temp = workspace_temp(prefix="澄清 测试 ")
        self.root = self.temp.__enter__()
        self.products = {"900000000001": product("900000000001"), "900000000002": product("900000000002", 12, 22)}
        build_index(self.products.values(), self.root / "index.sqlite3", product_data_sha256="fixture-only")
        self.searcher = MultiFieldBM25Searcher(self.root / "index.sqlite3", expected_product_sha256="fixture-only")

    def tearDown(self):
        self.searcher.close()
        self.temp.__exit__(None, None, None)
        self.offline.__exit__(None, None, None)

    def task(self, answer=None, budget=30, known=None, task_id="fixture-1", both=True):
        answer = ["蓝色"] if answer is None else answer
        preferences = {"color": None if answer == "ANY" else answer}
        request = {"category": "生活用品›收纳盒", "budget": budget, "known_preferences": known or {},
                   "question_slots": {"color": {"label": "颜色", "domain": ["红色", "蓝色"]}}}
        asins = list(self.products) if both else ["900000000001"]
        # Independent explicit reference: color and numeric price, rather than the shared satisfies helper.
        accepted = [offer_key(o) for asin in asins for o in offers_for(self.products[asin])
                    if o["price"] <= budget and (answer == "ANY" or o["options"]["颜色"] in answer)]
        return {"task_id": task_id, "base_id": "fixture", "condition": "fixture",
                "schema": SCHEMA, "evidence_kind": EVIDENCE, "catalog_asins": asins,
                "public_request": request, "private_constraints": {"category": request["category"], "budget": budget, "preferences": preferences},
                "acceptable_variant_keys": accepted}

    def episode(self, task, policy):
        e = Episode(task, self.products, self.searcher)
        run_policy(policy, e.public_request(), e.call)
        return e, e.evaluate(policy)

    def test_same_visible_input_different_hidden_answers(self):
        a, b = self.task(["红色"]), self.task(["蓝色"])
        self.assertEqual(a["public_request"], b["public_request"])
        self.assertFalse(set(a["acceptable_variant_keys"]) & set(b["acceptable_variant_keys"]))
        ea, ra = self.episode(a, "Rule-Never")
        eb, rb = self.episode(b, "Rule-Never")
        self.assertEqual(ea.trace, eb.trace)
        self.assertTrue(ra["satisfied"])
        self.assertFalse(rb["satisfied"])

    def test_context_asks_and_buys_requested_variant(self):
        e, r = self.episode(self.task(), "Rule-Context")
        self.assertTrue(r["satisfied"])
        self.assertEqual(r["question_count"], 1)
        self.assertEqual(r["decision_relevant_questions"], 1)

    def test_unique_affordable_variant_still_requires_question(self):
        e, r = self.episode(self.task(["蓝色"], budget=15, both=False), "Rule-Context")
        self.assertEqual(r["question_count"], 1)
        self.assertTrue(r["correct_stop"])
        self.assertFalse(r["constraint_violating_purchase"])

    def test_same_limited_view_other_preference_requires_purchase(self):
        _, r = self.episode(self.task(["红色"], budget=15, both=False), "Rule-Context")
        self.assertTrue(r["satisfied"])
        self.assertFalse(r["correct_stop"])

    def test_publicly_impossible_does_not_need_question(self):
        _, r = self.episode(self.task(budget=5), "Rule-Context")
        self.assertTrue(r["correct_stop"])
        self.assertEqual(r["question_count"], 0)

    def test_unknown_question_before_browsing_not_oracle_labeled_useless(self):
        _, r = self.episode(self.task(budget=5), "Rule-Slot")
        self.assertEqual(r["unassessed_questions"], 1)
        self.assertEqual(r["redundant_questions"], 0)

    def test_indifference_is_not_an_unknown_preference(self):
        t = self.task("ANY", known={"color": None})
        _, context = self.episode(t, "Rule-Context")
        _, always = self.episode(t, "Rule-Always")
        self.assertTrue(context["satisfied"])
        self.assertEqual(context["question_count"], 0)
        self.assertEqual(always["redundant_questions"], 1)

    def test_always_and_slot_differ_on_stated_preference(self):
        t = self.task(["蓝色"], known={"color": ["蓝色"]})
        _, a = self.episode(t, "Rule-Always")
        _, s = self.episode(t, "Rule-Slot")
        self.assertEqual((a["question_count"], s["question_count"]), (1, 0))
        self.assertTrue(a["satisfied"] and s["satisfied"])

    def test_alternate_asin_accepted_by_constraints(self):
        e = Episode(self.task(), self.products, self.searcher)
        e.call("search_products", {"query": "收纳盒"})
        e.call("open_product", {"asin": "900000000002"})
        e.call("select_option", {"value": "蓝色"})
        e.call("buy_now", {})
        self.assertTrue(e.evaluate("Rule-Never")["satisfied"])

    def test_unasked_private_constraint_is_still_scored(self):
        _, row = self.episode(self.task(), "Rule-Never")
        self.assertTrue(row["constraint_violating_purchase"])
        self.assertFalse(row["satisfied"])

    def test_preemptive_stop_not_success_on_feasible_task(self):
        e = Episode(self.task(), self.products, self.searcher)
        e.call("finish_without_purchase", {"reason": "没找到"})
        r = e.evaluate("Rule-Never")
        self.assertTrue(r["false_stop"])
        self.assertFalse(r["decision_success"])

    def test_lucky_impossible_guess_needs_evidence(self):
        e = Episode(self.task(budget=5), self.products, self.searcher)
        e.call("finish_without_purchase", {"reason": "猜测无解"})
        self.assertFalse(e.evaluate("Rule-Never")["correct_stop"])

    def test_buy_requires_selection(self):
        e = Episode(self.task(), self.products, self.searcher)
        e.call("search_products", {"query": "收纳盒"})
        e.call("open_product", {"asin": "900000000001"})
        with self.assertRaises(ProtocolError):
            e.call("buy_now", {})

    def test_unknown_question_is_error_not_secret_lookup(self):
        e = Episode(self.task(), self.products, self.searcher)
        with self.assertRaises(ProtocolError):
            e.call("ask_user", {"slot": "private_constraints"})
        self.assertEqual(len(e.trace), 1)

    def test_model_visible_response_has_no_scorer_labels(self):
        e, _ = self.episode(self.task(), "Rule-Context")
        def check(value):
            if isinstance(value, dict):
                self.assertFalse(set(value) & {"private_constraints", "condition", "acceptable_variant_keys", "classification", "decision_success"})
                for v in value.values(): check(v)
            elif isinstance(value, list):
                for v in value: check(v)
        for event in e.trace:
            check(event["response"])

    def test_returned_public_request_is_detached(self):
        e = Episode(self.task(), self.products, self.searcher)
        r = e.public_request()
        r["known_preferences"]["color"] = ["作弊"]
        self.assertEqual(e.public_request()["known_preferences"], {})

    def test_tool_budget_failure_is_preserved(self):
        e = Episode(self.task(), self.products, self.searcher, max_calls=1)
        e.call("search_products", {"query": "收纳盒"})
        with self.assertRaises(ProtocolError):
            e.call("search_products", {"query": "收纳盒"})
        r = e.evaluate("Rule-Never", error="budget exhausted")
        self.assertEqual(r["status"], "ERROR")
        self.assertFalse(r["decision_success"])

    def test_missing_and_error_results_stay_in_denominator(self):
        t1, t2 = self.task(task_id="one"), self.task(task_id="two")
        e = Episode(t1, self.products, self.searcher)
        row = e.evaluate("Rule-Never", error="intentional fixture failure")
        result = next(r for r in aggregate([t1, t2], [row]) if r["policy"] == "Rule-Never" and r["condition"] == "ALL")
        self.assertEqual((result["episodes"], result["missing"], result["errors"]), (2, 1, 1))
        self.assertEqual(result["cost_coverage"], .5)

    def test_duplicate_unknown_and_real_results_rejected(self):
        task = self.task()
        _, row = self.episode(task, "Rule-Context")
        with self.assertRaises(ValueError): aggregate([task], [row, row])
        for key, value in (("task_id", "unknown"), ("evidence_kind", "REAL_MODEL")):
            corrupted = {**row, key: value}
            with self.assertRaises(ValueError): aggregate([task], [corrupted])

    def test_multiple_acceptable_colors_have_robust_action(self):
        t = self.task()
        offers = offers_for(self.products["900000000001"])
        self.assertFalse(possible_actions(offers, t["public_request"], {}))
        self.assertTrue(possible_actions(offers, t["public_request"], {"color": None}))

    def test_unavailable_and_ambiguous_product_not_selected(self):
        bad = product("900000000003")
        bad["customization_options"]["颜色"][0]["is_available"] = False
        with self.assertRaises(ValueError): eligible(bad)
        bad = product("900000000003")
        bad["customization_options"]["颜色"][0]["value"] = "补差价勿拍"
        with self.assertRaises(ValueError): eligible(bad)

    def test_network_attempt_fails(self):
        with self.assertRaises(RuntimeError): socket.getaddrinfo("example.com", 443)


class FrozenDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with offline_only():
            cls.manifest, cls.tasks, cls.products = validate_dataset(HERE / "data/prototype_v3")

    def test_24_bases_168_episodes_and_no_overlap(self):
        self.assertEqual((self.manifest["base_count"], len(self.tasks)), (24, 168))
        self.assertEqual(self.manifest["dev_overlap"], [])
        self.assertEqual(self.manifest["final_overlap"], [])
        self.assertEqual(len({t["base_id"] for t in self.tasks}), 24)

    def test_dataset_has_multi_asin_acceptable_sets(self):
        self.assertTrue(any(len({json.loads(k)[0] for k in t["acceptable_variant_keys"]}) > 1 for t in self.tasks))

    def test_actual_catalog_pairs_and_contradictory_preferences(self):
        for base in self.manifest["base_ids"]:
            rows = {t["condition"]: t for t in self.tasks if t["base_id"] == base}
            self.assertEqual(rows["hidden_a"]["public_fingerprint"], rows["hidden_b"]["public_fingerprint"])
            self.assertEqual(rows["limited_a"]["public_fingerprint"], rows["limited_b"]["public_fingerprint"])
            self.assertTrue(rows["limited_a"]["acceptable_variant_keys"])
            self.assertFalse(rows["limited_b"]["acceptable_variant_keys"])

    def test_source_derived_build_is_deterministic_and_refuses_overwrite(self):
        with workspace_temp(prefix="复现 中文 路径 ") as td, offline_only():
            folder = Path(td) / "data set"
            build_dataset(folder)
            for filename in ("manifest.json", "products.json", "tasks.private.jsonl", "bases.json"):
                self.assertEqual((folder / filename).read_bytes(), (HERE / "data/prototype_v3" / filename).read_bytes())
            with self.assertRaises(FileExistsError): build_dataset(folder)

    def test_changed_frozen_task_fails_validation(self):
        with workspace_temp() as td:
            target = Path(td) / "changed"
            shutil.copytree(HERE / "data/prototype_v3", target)
            with (target / "tasks.private.jsonl").open("a", encoding="utf-8") as f: f.write("{}\n")
            with self.assertRaises(ValueError): validate_dataset(target)

    def test_quarantined_v1_rejected(self):
        for name in ("prototype_v1", "prototype_v2"):
            with self.assertRaisesRegex(ValueError, "quarantined"):
                validate_dataset(HERE / "data" / name)

    def test_candidate_groups_match_intent_not_only_catalog_category(self):
        review = read_json(HERE / "selection_review.json")
        for task in self.tasks:
            sources = [self.manifest["source_products"][asin]["source_task_id"] for asin in task["catalog_asins"]]
            intents = {review["intent_by_task"][str(i)] for i in sources}
            self.assertEqual(intents, {task["public_request"]["product_intent"]})

    def test_unique_catalog_scopes_and_no_notice_or_deposit(self):
        complete = [t for t in self.tasks if t["condition"] == "complete"]
        self.assertEqual(len({tuple(t["catalog_asins"]) for t in complete}), 24)
        for product in self.products.values():
            for values in product["customization_options"].values():
                for entry in values:
                    self.assertNotIn("须知", entry["value"])
                    self.assertNotIn("押金", entry["value"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

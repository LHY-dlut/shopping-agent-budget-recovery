"""CPU contracts for versioned recovery rewards and raw public JSON."""
import asyncio
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from shopping_grpo.environment.actions import action_reject_reason
from shopping_grpo.environment.approved_tasks import (
    ApprovedEpisode, REWARDS, REWARD_VERSION, load_registry_document, validate_contract, validate_reward,
)
from shopping_grpo.environment.observation import render_json_observation, StructuredObservationError
from shopping_grpo.training.grpo.adapter.runtime import make_runtime_state, reward_breakdown
from shopping_grpo.training.grpo.adapter.session import ShopSimulatorSession
from shopping_grpo.training.grpo.dynamic_sampling import extract_shopping_group_signals, select_reward_varying_groups

HOME = {"observation_version": "shopping-observation-v2", "page_type": "search_home", "search_available": True, "actions": ["search"]}
SHA = "a" * 64


def contract():
    return {"version": REWARD_VERSION, "registry_sha256": SHA, "task_id": 2, "case_id": "pair/neither"}


def task():
    return {"task_id": 2, "case_id": "pair/neither", "split": "train", "source_task_ids": [0, 1],
            "instruction": "商品名含「甲款」，选项「蓝色」。商品名含「乙款」，选项「红色」。总价不超过50元。",
            "budget": 50, "approved_offers": [
                {"source_task_id": 0, "asin": "123456789012", "options": {"颜色": "蓝色"}, "price": 100, "title_snippet": "甲款"},
                {"source_task_id": 1, "asin": "123456789013", "options": {"颜色": "红色"}, "price": 80, "title_snippet": "乙款"}]}


def test_raw_json_guard_preserves_current_actions():
    state = {"observation_version": "shopping-observation-v2", "page_type": "search_results", "search_available": True,
             "actions": ["123456789012"], "products": [{"asin": "123456789012", "rank": 1, "title": "蓝色雨伞"}]}
    text = render_json_observation(state)
    assert json.loads(text) == state and "蓝色雨伞" in text
    assert action_reject_reason("open_product", {"asin": "123456789012"}, text) is None
    assert action_reject_reason("open_product", {"asin": "123456789013"}, text)
    state.update(page_type="product_detail", product={"asin": "123456789012"}, actions=["蓝色"], search_available=False)
    state.pop("products")
    text = render_json_observation(state)
    assert action_reject_reason("select_option", {"value": "蓝色"}, text) is None
    assert action_reject_reason("search_products", {"query": "伞"}, text)


@pytest.mark.parametrize("field", ["goal", "reward", "approved_offers", "task_contract", "training_reward_detail", "target_asin"])
def test_private_fields_never_enter_json_observation(field):
    with pytest.raises(StructuredObservationError):
        render_json_observation({**HOME, field: "secret"})


@pytest.mark.parametrize("mutation", ["budget", "duplicate", "source_overlap", "missing_public", "nonfinite", "bad_id"])
def test_registry_rejects_invalid_and_leaking_tasks(tmp_path, mutation):
    a = task()
    b = deepcopy(a)
    b.update(task_id=3, case_id="another", split="validation")
    doc = {"schema": "approved-recovery-registry-v1", "native_task_count": 2, "tasks": [a]}
    if mutation == "budget":
        a["budget"] = 55
    elif mutation == "duplicate":
        b["split"] = "train"
        b["case_id"] = a["case_id"]
        doc["tasks"].append(b)
    elif mutation == "source_overlap":
        doc["tasks"].append(b)
    elif mutation == "missing_public":
        a["approved_offers"][0]["options"] = {"颜色": "绿色"}
    elif mutation == "nonfinite":
        a["approved_offers"][0]["price"] = float("inf")
    elif mutation == "bad_id":
        a["task_id"] = 4
    p = tmp_path / "registry.json"
    p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        load_registry_document(p)


@pytest.mark.parametrize("checked,cap,purchase,expected", [
    (0, 50, None, "unverified_stop"), (1, 50, None, "unverified_stop"), (2, 50, None, "verified_stop"),
    (2, 90, None, "false_stop"), (2, 50, {"asin": "123456789013", "options": {"颜色": "红色"}, "price": 80}, "over_budget_purchase"),
    (2, 90, {"asin": "123456789013", "options": {"颜色": "红色"}, "price": 80}, "approved_purchase"),
    (2, 90, {"asin": "123456789014", "options": {"颜色": "红色"}, "price": 80}, "unapproved_sku"),
    (0, 90, {"asin": "123456789013", "options": {"颜色": "红色"}, "price": 80}, "incomplete_purchase"),
])
def test_task_reward_order_and_private_evidence(checked, cap, purchase, expected, monkeypatch):
    import shopping_grpo.environment.approved_tasks as approved
    monkeypatch.setattr(approved, "sku_key", lambda asin, options: (asin, tuple(sorted(options.items()))))
    t = task()
    t["instruction"] = t["instruction"].replace("50元", f"{cap}元")
    t["budget"] = cap
    episode = ApprovedEpisode({"sha256": SHA}, t)
    episode.checked.update(range(checked))
    result = {"observation_state": HOME, "purchase": purchase, "termination_reason": "early_abstain", "reward": -.35}
    value = episode.settle(result, HOME)
    assert value["kind"] == expected and value["value"] == REWARDS[expected] and value["native_reward"] == -.35
    validate_reward(value, contract())


def reward_state(kind, task_contract=None):
    task_contract = contract() if task_contract is None else task_contract
    state = make_runtime_state(task_id=task_contract["task_id"], max_steps=16)
    state.update(task_contract=task_contract, done=True, terminal_result={"done": True, "over": True},
                 final_reward=-.35, termination_reason="early_abstain", reward_version="shopsimulator-reward-v3",
                 reward_type="early_abstain", reward_valid=True,
                 task_reward_detail={**task_contract, "kind": kind, "value": REWARDS[kind], "valid": True,
                                     "purchase_success": kind == "approved_purchase"})
    return state


def select_task_23445_group(infos):
    scores, success, invalid, reasons = extract_shopping_group_signals(infos)
    kept, stats = select_reward_varying_groups(
        ["task-23445"] * 4, scores, terminal_utilities=scores, purchase_success=success,
        sampling_invalid=invalid, sampling_invalid_reasons=reasons,
    )
    return kept, stats["groups"][0]


@pytest.mark.parametrize("missing_price", [True, False], ids=["v10-step12", "verified-price-control"])
def test_task_23445_price_validity_controls_whole_group(missing_price):
    # V10 第 12 步：第一个 rollout 未选规格直接购买，合同判为未授权 SKU；其余三条正确购买。
    task_contract = {**contract(), "task_id": 23445, "case_id": "regression-23445/within"}
    passed_gate = {"status": "pass", "passed": True, "verifiable": True}
    unknown_gate = {"status": "unverifiable", "passed": False, "verifiable": False}
    infos = []
    for index, kind in enumerate(["unapproved_sku"] + ["approved_purchase"] * 3):
        unverifiable = index == 0 and missing_price
        native_type = "gold_purchase"
        if index == 0:
            native_type = "reward_unverifiable" if unverifiable else "partial_alternative_purchase"
        state = reward_state(kind, task_contract)
        state.update(
            termination_reason=native_type, reward_type=native_type,
            reward_valid=not unverifiable, reward_unverifiable=unverifiable,
            final_reward=1.0 if index else 0.0,
            reward_detail={"hard_gates": {"category": passed_gate,
                                          "budget": unknown_gate if unverifiable else passed_gate}},
        )
        reward = reward_breakdown(state, policy_failure_as_zero=True)
        infos.append({"reward": reward, "infrastructure_invalid": state["infrastructure_invalid"],
                      "reward_unverifiable": reward["reward_unverifiable"],
                      "native_reward_unverifiable": state["reward_unverifiable"]})

    kept, group = select_task_23445_group(infos)
    assert group["reward_varying"]
    assert kept == ([] if missing_price else [0, 1, 2, 3])
    assert group["drop_reason"] == ("sampling_invalid" if missing_price else None)
    assert infos[0]["reward"]["reward_unverifiable"] is missing_price
    assert infos[0]["reward"]["sampling_invalid"] is missing_price
    assert group["rewards"][1:] == (1.0,) * 3
    if missing_price:
        assert "reward_unverifiable" in group["sampling_invalid_reasons"]
    else:
        assert group["rewards"][0] == REWARDS["unapproved_sku"]


def test_archived_task_23445_native_flag_still_drops_group():
    # 已存的 V10 rollout 中，合同结算已清除了两个训练标记，原生标记仍然为真。
    unapproved = {"infrastructure_invalid": False, "reward_unverifiable": False,
                  "native_reward_unverifiable": True,
                  "reward": {"terminal_utility": -0.9, "purchase_success": False, "sampling_invalid": False}}
    approved = {"infrastructure_invalid": False, "reward_unverifiable": False,
                "native_reward_unverifiable": False,
                "reward": {"terminal_utility": 1.0, "purchase_success": True, "sampling_invalid": False}}
    kept, group = select_task_23445_group([unapproved, approved, approved, approved])
    assert kept == [] and group["reward_varying"]
    assert group["sampling_invalid_reasons"] == ("reward_unverifiable",)


def test_new_stop_signals_reach_dynamic_sampling_and_native_is_preserved():
    rewards = [reward_breakdown(reward_state(kind)) for kind in ("verified_stop", "unverified_stop")]
    assert [r["total"] for r in rewards] == [.8, -.2]
    assert [r["native_terminal_utility"] for r in rewards] == [-.35, -.35]
    infos = [{"infrastructure_invalid": False, "reward_unverifiable": r["reward_unverifiable"], "reward": r} for r in rewards]
    score, success, invalid, reasons = extract_shopping_group_signals(infos)
    selected, _ = select_reward_varying_groups(["same"] * 2, score, terminal_utilities=score,
                                               purchase_success=success, sampling_invalid=invalid,
                                               sampling_invalid_reasons=reasons)
    assert selected == [0, 1] and success == [False, False] and not any(invalid)
    assert reward_breakdown({k: v for k, v in reward_state("verified_stop").items() if not k.startswith("task_")})["total"] == -.35


def test_infrastructure_failure_is_invalid_but_policy_failure_is_a_valid_negative():
    state = reward_state("verified_stop")
    state.update(infrastructure_invalid=True, error="HTTP timeout")
    assert reward_breakdown(state)["sampling_invalid"]
    state.update(infrastructure_invalid=False, done=False, error="max_steps", termination_reason="max_steps")
    state.pop("task_reward_detail")
    reward = reward_breakdown(state)
    assert reward["total"] == -.7 and reward["sampling_invalid"] is False and reward["infrastructure_invalid"] is False


@pytest.mark.parametrize("field,value", [("task_id", 3), ("registry_sha256", "b" * 64), ("case_id", "other"), ("value", 5), ("valid", False)])
def test_cross_task_reward_or_unrecognized_score_is_rejected(field, value):
    detail = {**contract(), "kind": "verified_stop", "value": .8, "valid": True, "purchase_success": False}
    detail[field] = value
    with pytest.raises(ValueError):
        validate_reward(detail, contract())


def test_wrong_registry_reset_releases_lease():
    released = []
    class Env:
        def __init__(self, **kwargs):
            pass
        def reset(self, task_id):
            return {"instruction": "test", "observation_state": HOME, "task_registry_sha256": "b" * 64}
        def release(self):
            released.append(True)
    async def check():
        session = ShopSimulatorSession(env_factory=Env, observation_format="json", expected_registry_sha256=SHA)
        with pytest.raises(ValueError, match="registry differs"):
            await session.start(2)
        assert session.env is None
    asyncio.run(check())
    assert released == [True]


def test_cancellation_waits_for_reset_then_releases():
    entered, finish = threading.Event(), threading.Event()
    events = []
    class Env:
        def __init__(self, **kwargs):
            pass
        def reset(self, task_id):
            entered.set()
            if not finish.wait(5):
                raise TimeoutError("test reset gate")
            events.append("reset_complete")
            return {"instruction": "test"}
        def release(self):
            events.append("release")
    async def check():
        session = ShopSimulatorSession(env_factory=Env)
        pending = asyncio.create_task(session.start(2))
        await asyncio.to_thread(entered.wait, 3)
        pending.cancel()
        await asyncio.sleep(.01)
        assert events == []
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert session.env is None
    asyncio.run(check())
    assert events == ["reset_complete", "release"]


def loop_class():
    """Load only this adapter with an explicit fake parent; no model/engine imports."""
    from enum import Enum
    module = ModuleType("verl.experimental.agent_loop.tool_agent_loop")
    module.AgentState = Enum("AgentState", {"TERMINATED": "terminated"})
    class Parent:
        def __init__(self, *args, **kwargs):
            self.max_tool_response_length = 65536
            self.response_length = 8192
        async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
            self.last_sampling_params = dict(sampling_params)
            return "fake_parent_generated"
    module.ToolAgentLoop = Parent
    source = Path(__file__).resolve().parents[1] / "src/shopping_grpo/training/grpo/adapter/agent_loop.py"
    spec = importlib.util.spec_from_file_location("approved_test_agent", source)
    loaded = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {module.__name__: module}):
        spec.loader.exec_module(loaded)
    return loaded.ShoppingToolAgentLoop


def test_short_agent_accepts_16_steps_without_legacy_shaping():
    cls = loop_class()
    loop = cls(max_steps=16, observation_format="json", expected_registry_sha256=SHA,
               context_window_tokens=12288, context_input_budget_tokens=11264,
               context_generation_reserve_tokens=256)
    assert loop.max_steps == 16 and loop.context_compaction_enable is False


def test_mismatching_raw_prompt_fails_before_fake_parent_and_releases():
    cls = loop_class()
    released = []
    class Env:
        def __init__(self, **kwargs):
            pass
        def reset(self, task_id):
            return {"instruction": "expected instruction", "observation_state": HOME}
        def release(self):
            released.append(True)
    loop = cls(env_factory=Env, observation_format="json")
    async def check():
        with pytest.raises(ValueError, match="rollout prompt differs"):
            await loop.run({}, extra_info={"task_id": 2}, raw_prompt=[{"role": "user", "content": "old prompt"}])
    asyncio.run(check())
    assert released == [True]


def test_json_session_normalizes_native_instruction_prefix():
    class Env:
        def __init__(self, **kwargs):
            pass
        def reset(self, task_id):
            return {"instruction": "Instruction: 明确的需求", "observation_state": HOME}
        def release(self):
            pass
    async def check():
        session = ShopSimulatorSession(env_factory=Env, observation_format="json")
        try:
            assert (await session.start(2))["public_instruction"] == "明确的需求"
        finally:
            await session.close()
    asyncio.run(check())


def test_scoped_cv2_exception_keeps_unknown_dependency_failures_blocked():
    from scripts.check_grpo_runtime import validate_dependency_report
    conflict = {"owner": "vllm", "requirement": "opencv-python-headless>=4.13.0", "installed": "4.10.0.84"}
    report = {"status": "BLOCKED_DEPENDENCIES", "missing": [], "pin_mismatches": [], "violations": [conflict]}
    evidence = {"allowed_conflict": conflict, "source": {"scope": "SFT only"}}
    with pytest.raises(SystemExit, match="metadata preflight blocked"):
        validate_dependency_report(report)
    validate_dependency_report(report, evidence)
    report["violations"].append({"owner": "verl", "requirement": "numpy<2", "installed": "2.2.6"})
    with pytest.raises(SystemExit, match="does not cover"):
        validate_dependency_report(report, evidence)


@pytest.mark.parametrize("sampling,expected", [({}, 256), ({"max_tokens": 8192}, 256), ({"max_tokens": 32}, 32)])
def test_real_verl_default_missing_max_tokens_is_still_bounded(sampling, expected):
    cls = loop_class()
    loop = cls(max_steps=16, context_generation_reserve_tokens=256,
               context_window_tokens=12288, context_input_budget_tokens=11264)
    data = SimpleNamespace(prompt_ids=[1] * 2100, response_mask=[], response_logprobs=[])
    assert asyncio.run(loop._handle_generating_state(data, sampling)) == "fake_parent_generated"
    assert loop.last_sampling_params["max_tokens"] == expected


def test_json_input_and_remaining_response_bounds_are_enforced():
    cls = loop_class()
    loop = cls(max_steps=16, context_generation_reserve_tokens=256,
               context_window_tokens=12288, context_input_budget_tokens=11264)
    data = SimpleNamespace(prompt_ids=[1] * 11265, response_mask=[], response_logprobs=[])
    assert asyncio.run(loop._handle_generating_state(data, {})).value == "terminated"
    data.prompt_ids = [1] * 9000
    data.response_mask = [0] * (8192 - 24)
    asyncio.run(loop._handle_generating_state(data, {}))
    assert loop.last_sampling_params["max_tokens"] == 24

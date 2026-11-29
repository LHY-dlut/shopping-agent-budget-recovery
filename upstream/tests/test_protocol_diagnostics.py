import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts.aggregate_offline import operational_metrics
from scripts.check_grpo_runtime import validate_non_thinking
from scripts.plan_pipeline import build_plan
from scripts.train_grpo import parse_args, plan_command
from scripts.verify_grpo_smoke import inspect
from scripts.evaluate_shop_benchmark import execute_evaluation
from shopping_grpo.environment.context import VllmChatTokenCounter
from shopping_grpo.evaluation.rollout import OpenAIChatClient, collect_for_task
from shopping_grpo.training.sft.dataset import build_supervised_example


def test_sft_all_renderings_receive_explicit_non_thinking():
    class SpyTemplate:
        calls = []
        def apply_chat_template(self, messages, **kwargs):
            self.calls.append(kwargs)
            return ''.join(f"<{row['role']}>{row.get('content', '')}</{row['role']}>" for row in messages) + ("<assistant>" if kwargs["add_generation_prompt"] else "")
        def __call__(self, text, **kwargs):
            return {"input_ids": list(map(ord, text))}
    template = SpyTemplate()
    example = build_supervised_example([{"role": "user", "content": "question"}, {"role": "assistant", "content": "action"}], [], template)
    assert example is not None
    assert len(template.calls) == 3
    assert all(call.get("enable_thinking") is False for call in template.calls)


def test_grpo_non_thinking_is_required_and_override_protected():
    validate_non_thinking({"data": {"apply_chat_template_kwargs": {"enable_thinking": False}}})
    for config in ({}, {"data": {"apply_chat_template_kwargs": {"enable_thinking": True}}}):
        with pytest.raises(SystemExit, match="enable_thinking"):
            validate_non_thinking(config)
    with pytest.raises(SystemExit, match="controlled"):
        plan_command(parse_args(["--dry-run", "--", "data.apply_chat_template_kwargs.enable_thinking=true"]))


def test_completion_and_token_count_share_template_kwargs():
    requests = []
    def transport(url, payload, headers, timeout):
        requests.append(payload)
        if url.endswith("/tokenize"):
            return {"count": 10}
        return {"choices": [{"message": {"role": "assistant", "content": "done"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
    kwargs = {"enable_thinking": False}
    counter = VllmChatTokenCounter("fixture", "http://fixture/v1", "EMPTY", transport=transport, chat_template_kwargs=kwargs)
    client = OpenAIChatClient("fixture", "http://fixture/v1", "EMPTY", context_window=1024,
                              max_tokens=32, context_safety_margin=32, token_counter=counter,
                              transport=transport, chat_template_kwargs=kwargs)
    client.complete([{"role": "user", "content": "test"}], [])
    assert len(requests) == 2
    assert all(request["chat_template_kwargs"] == kwargs for request in requests)
    assert client.last_usage["total_tokens"] == 12


def test_missing_telemetry_is_null_and_negative_cost_is_rejected():
    result = operational_metrics([{"task_id": 1}])
    assert result["elapsed_seconds"] == {"observed_count": 0, "sum": None, "mean": None}
    assert result["model_usage"]["total_tokens"]["sum"] is None
    with pytest.raises(ValueError, match="finite non-negative"):
        operational_metrics([{"elapsed_seconds": -1}])


def test_failed_model_call_keeps_elapsed_cost_and_environment_cleanup():
    class Env:
        released = False
        def __init__(self, **kwargs):
            pass
        def reset(self, task_id):
            return {"instruction": "fixture task"}
        def release(self):
            Env.released = True
    class Client:
        def complete(self, messages, tools):
            raise TimeoutError("fixture timeout")
    result = collect_for_task({"task_id": 1}, Client(), env_factory=Env)
    assert Env.released and result["status"] == "error"
    assert result["elapsed_seconds"] >= 0
    assert len(result["completion_calls"]) == 1
    assert result["completion_calls"][0]["succeeded"] is False
    assert result["completion_calls"][0]["usage"] is None


def test_group_diagnostics_do_not_double_count_update_rollouts(tmp_path):
    path = tmp_path / "diagnostics.jsonl"
    groups = [{"drop_reason": "constant_reward", "accepted": False}, {"drop_reason": None, "accepted": True}]
    events = [{"event": "generation_batch", "groups": groups, "rollouts": [{"reward_type": "wrong_purchase"}]},
              {"event": "skipped_update"}, {"event": "optimizer_step", "groups": groups, "metrics": {"grad_norm": 1}}]
    path.write_text(''.join(json.dumps(row) + "\n" for row in events))
    result = inspect(path)["sampling_diagnostics"]
    assert result["groups_observed"] == 2
    assert result["constant_reward_group_rate"] == .5
    assert result["accepted_groups"] == 1
    assert result["skipped_updates"] == 1


def test_pipeline_defaults_to_development_without_spawning():
    with patch("subprocess.Popen", side_effect=AssertionError("must not spawn")):
        result = build_plan()
    assert result["evaluation"]["task_manifest"].endswith("development\\tasks.jsonl") or result["evaluation"]["task_manifest"].endswith("development/tasks.jsonl")
    assert result["evaluation"]["purpose"] == "development/custom"


@pytest.mark.parametrize("exception,expected", [(RuntimeError("fixture failure"), "FAILED"), (KeyboardInterrupt(), "CANCELLED")])
def test_evaluation_run_failure_and_cancel_do_not_persist_api_key(tmp_path, exception, expected):
    class Record:
        run_id = "fixture-unit-test"
        def __init__(self, **kwargs):
            self.config = kwargs["config"]
            assert "api_key" not in self.config
        def transition(self, status, **kwargs):
            statuses.append(status)
    statuses = []
    benchmark = tmp_path / "fixture.jsonl"
    benchmark.write_text('{"task_id":1}\n')
    args = SimpleNamespace(benchmark=benchmark, api_key="SECRET_FIXTURE", output=tmp_path / "out.jsonl",
                           summary=tmp_path / "summary.json", base_url="http://fixture", max_steps=1,
                           model_revision="a" * 40)
    with patch("scripts.evaluate_shop_benchmark.RunRecord", Record), \
         patch("scripts.evaluate_shop_benchmark.collect_tasks", side_effect=exception):
        with pytest.raises(type(exception)):
            execute_evaluation(args, [{"task_id": 1}], object())
    assert statuses == ["RUNNING", expected]

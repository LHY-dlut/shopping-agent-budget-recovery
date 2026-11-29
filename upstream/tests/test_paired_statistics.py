import pytest

from shopping_grpo.evaluation.paired import paired_binary_comparison
from shopping_grpo.evaluation.summary import _is_strict_success


def test_paired_bootstrap_reproducible_and_counts_ties():
    left = [True, False, False, True]
    right = [False, True, False, True]
    result = paired_binary_comparison(left, right, samples=1000, seed=7)
    assert result == paired_binary_comparison(left, right, samples=1000, seed=7)
    assert (result["improved"], result["regressed"], result["tied"]) == (1, 1, 2)
    assert result["success_rate_delta"] == 0
    assert result["paired_task_bootstrap"]["lower"] < 0 < result["paired_task_bootstrap"]["upper"]
    assert result["mcnemar_exact_two_sided_p"] == 1
    assert "not training-seed" in result["paired_task_bootstrap"]["scope"]


def test_paired_sign_reversal_and_all_ties():
    left, right = [False] * 5, [True] * 5
    forward = paired_binary_comparison(left, right, samples=100)
    backward = paired_binary_comparison(right, left, samples=100)
    assert forward["success_rate_delta"] == -backward["success_rate_delta"] == 1
    assert forward["mcnemar_exact_two_sided_p"] == .0625
    tied = paired_binary_comparison(left, left, samples=100)
    assert tied["paired_task_bootstrap"]["degenerate"]
    assert tied["paired_task_bootstrap"]["lower"] == tied["paired_task_bootstrap"]["upper"] == 0


@pytest.mark.parametrize("left,right,samples", [([], [], 100), ([True], [], 100), ([1], [0], 100), ([True], [False], 0)])
def test_invalid_paired_inputs_rejected(left, right, samples):
    with pytest.raises(ValueError):
        paired_binary_comparison(left, right, samples=samples)


def test_infrastructure_failure_cannot_be_strict_success():
    item = {"status": "done", "done": True, "terminal_result": {"done": True, "over": True, "reward_detail": {
        "reward_version": "shopsimulator-reward-v3", "reward_type": "gold_purchase", "reward_valid": True,
        "purchase_success": True, "termination_reason": "gold_purchase"}}}
    assert _is_strict_success(item)
    assert not _is_strict_success({**item, "infrastructure_invalid": True})
    assert not _is_strict_success({**item, "error": {"type": "TimeoutError"}})

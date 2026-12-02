"""CPU contract & math tests for V10 GiGPO (epistemic-state step-level anchor advantage)."""
import asyncio
import json
from pathlib import Path
import sys
import types

import pytest

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
REPO = WORKSPACE / 'upstream'
V9 = HERE / 'ready-v9'

for candidate in (str(HERE), str(REPO), str(REPO / 'src'), str(REPO / 'scripts')):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from gigpo_step_advantage import (
    canonical_observation_anchor,
    compute_gigpo_advantages,
    extract_checked_offer,
)
from launch import read
from run_pilot_session import add_measurement
from v9_ablation import ARM_PRESETS, cli as v9_cli, verify_gigpo_diagnostics


def test_epistemic_anchor_distinguishes_options_and_checked_history():
    # 1. Product detail BEFORE select_option vs AFTER select_option must have DIFFERENT hashes.
    detail_before = json.dumps({
        'page_type': 'product_detail',
        'product': {'asin': 'A1'},
        'selected_options': {},
        'selected_price': 100.0,
    }, ensure_ascii=False)
    detail_after = json.dumps({
        'page_type': 'product_detail',
        'product': {'asin': 'A1'},
        'selected_options': {'颜色': '黑色'},
        'selected_price': 80.0,
    }, ensure_ascii=False)
    h_before, pt1 = canonical_observation_anchor(detail_before, [])
    h_after, pt2 = canonical_observation_anchor(detail_after, [extract_checked_offer(detail_before)])
    assert pt1 == 'product_detail' and pt2 == 'product_detail'
    assert h_before != h_after

    # 2. Same product detail reached from two different search queries produces IDENTICAL hash.
    h_same, _ = canonical_observation_anchor(detail_after, [extract_checked_offer(detail_before)])
    assert h_same == h_after

    # 3. search_results BEFORE checking A1 vs AFTER checking A1 must have DIFFERENT hashes.
    sr = json.dumps({
        'page_type': 'search_results',
        'products': [{'asin': 'A1'}, {'asin': 'B2'}],
        'page': 1,
    }, ensure_ascii=False)
    h_sr_0, pt_sr = canonical_observation_anchor(sr, [])
    h_sr_1, _ = canonical_observation_anchor(sr, [extract_checked_offer(detail_after)])
    assert pt_sr == 'search_results'
    assert h_sr_0 != h_sr_1

    # 4. Guard retry state is separated from fresh visit.
    h_retry, _ = canonical_observation_anchor(detail_after, [extract_checked_offer(detail_before)], guard_retries=1)
    assert h_retry != h_after


def test_gigpo_flips_downgrade_sign_and_protects_single_rollout_loop():
    torch = pytest.importorskip('torch')

    # Group of 4 rollouts: rewards = [1.0 (gold), 0.5 (downgrade), 0.0, 0.0], mean = 0.375
    # Episode advantages (Dr.GRPO mean-centered): [+0.625, +0.125, -0.375, -0.375]
    # Layout per rollout (seq_len=10):
    #   turn 0 (home): tokens [0, 2) -> response_mask=1; tokens [2, 4) -> tool obs (mask=0)
    #   turn 1 (shared detail s_gold for rows 0 & 1; unique bad pages for rows 2 & 3): tokens [4, 6) -> mask=1
    #   turn 2 (row 1 only revisits s_loop twice; row 0 stops at turn 1):
    #     row 0 finishes at turn 1 (T=2); row 1 has extra step at [8, 10) (T=3).
    mask = torch.zeros((4, 10), dtype=torch.float32)
    mask[:, 0:2] = 1.0
    mask[:, 4:6] = 1.0
    mask[1, 8:10] = 1.0

    rewards = torch.zeros((4, 10), dtype=torch.float32)
    rewards[0, 5] = 1.0
    rewards[1, 9] = 0.5
    rewards[2, 5] = 0.0
    rewards[3, 5] = 0.0

    ep_scalars = torch.tensor([0.625, 0.125, -0.375, -0.375], dtype=torch.float32).unsqueeze(-1)
    ep_adv = ep_scalars * mask

    shopping = [
        {'turn_anchors': [
            {'turn_index': 0, 'start': 0, 'end': 2, 'state_hash': 'h_home', 'page_type': 'search'},
            {'turn_index': 1, 'start': 4, 'end': 6, 'state_hash': 'h_gold_detail', 'page_type': 'product_detail'},
        ]},
        {'turn_anchors': [
            {'turn_index': 0, 'start': 0, 'end': 2, 'state_hash': 'h_home', 'page_type': 'search'},
            {'turn_index': 1, 'start': 4, 'end': 6, 'state_hash': 'h_gold_detail', 'page_type': 'product_detail'},
            {'turn_index': 2, 'start': 8, 'end': 10, 'state_hash': 'h_unique_cheap', 'page_type': 'product_detail'},
        ]},
        {'turn_anchors': [
            {'turn_index': 0, 'start': 0, 'end': 2, 'state_hash': 'h_home', 'page_type': 'search'},
            {'turn_index': 1, 'start': 4, 'end': 6, 'state_hash': 'h_bad_2', 'page_type': 'product_detail'},
        ]},
        {'turn_anchors': [
            {'turn_index': 0, 'start': 0, 'end': 2, 'state_hash': 'h_home', 'page_type': 'search'},
            {'turn_index': 1, 'start': 4, 'end': 6, 'state_hash': 'h_bad_3', 'page_type': 'product_detail'},
        ]},
    ]

    updated, metrics = compute_gigpo_advantages(
        ep_adv, rewards, mask, ['u1'] * 4, shopping,
        gamma=0.95, step_weight=1.0, norm_by_std=False, exclude_step0=False,
    )

    assert metrics['gigpo/alignment_mismatches'] == 0.0
    assert metrics['gigpo/rows_missing_anchors'] == 0.0
    assert metrics['gigpo/nonhome_anchor_groups'] == 1.0
    assert metrics['gigpo/step0_anchor_groups'] == 1.0
    assert metrics['gigpo/sign_flips'] == 1.0

    # Tool-observation & pad tokens must remain strictly 0.0
    assert torch.equal(updated[mask == 0], torch.zeros_like(updated[mask == 0]))

    # At h_gold_detail: row 0 return = 1.0, row 1 return = 0.95 * 0.5 = 0.475 -> mean = 0.7375
    # row 1 A_step = 0.475 - 0.7375 = -0.2625 -> combined = 0.125 - 0.2625 = -0.1375 (FLIPPED NEGATIVE!)
    assert updated[1, 4].item() == pytest.approx(0.125 - 0.2625, abs=1e-5)
    assert updated[1, 4].item() < 0.0
    # Row 0 decisive buy gets boosted: 0.625 + 0.2625 = 0.8875
    assert updated[0, 4].item() == pytest.approx(0.625 + 0.2625, abs=1e-5)
    # Row 1's step 0 (good search!) remains POSITIVE (> 0)
    assert updated[1, 0].item() > 0.0
    # Row 1's unique turn 2 keeps pure episode advantage (+0.125)
    assert updated[1, 8].item() == pytest.approx(0.125, abs=1e-5)

    # Single-rollout self-loop protection: visiting the same hash twice inside 1 rollout gives 0 step_delta.
    loop_mask = torch.zeros((2, 6), dtype=torch.float32)
    loop_mask[0, 0:2] = 1.0
    loop_mask[0, 3:5] = 1.0
    loop_mask[1, 0:2] = 1.0
    loop_rew = torch.zeros((2, 6), dtype=torch.float32)
    loop_rew[0, 4] = 1.0
    loop_ep = torch.tensor([[0.5], [-0.5]]) * loop_mask
    loop_shop = [
        {'turn_anchors': [
            {'turn_index': 0, 'start': 0, 'end': 2, 'state_hash': 'h_self', 'page_type': 'product_detail'},
            {'turn_index': 1, 'start': 3, 'end': 5, 'state_hash': 'h_self', 'page_type': 'product_detail'},
        ]},
        {'turn_anchors': [
            {'turn_index': 0, 'start': 0, 'end': 2, 'state_hash': 'h_other', 'page_type': 'product_detail'},
        ]},
    ]
    loop_out, loop_metrics = compute_gigpo_advantages(
        loop_ep, loop_rew, loop_mask, ['u2', 'u2'], loop_shop, gamma=0.95, step_weight=1.0
    )
    assert loop_metrics['gigpo/nonhome_anchor_groups'] == 0.0
    assert torch.allclose(loop_out, loop_ep)


def test_gigpo_penalizes_wasteful_loop_vs_decisive_finish_via_gamma():
    torch = pytest.importorskip('torch')

    # Both row 0 and row 1 succeed (reward=1.0), but row 0 finishes in 1 turn from s_fork,
    # whereas row 1 wastes 4 extra turns before succeeding.
    mask = torch.zeros((2, 12), dtype=torch.float32)
    mask[0, 0:2] = 1.0
    mask[1, 0:10] = 1.0
    rew = torch.zeros((2, 12), dtype=torch.float32)
    rew[0, 1] = 1.0
    rew[1, 9] = 1.0
    ep_adv = torch.zeros((2, 12), dtype=torch.float32)
    shopping = [
        {'turn_anchors': [
            {'turn_index': 1, 'start': 0, 'end': 2, 'state_hash': 's_fork', 'page_type': 'product_detail'},
        ]},
        {'turn_anchors': [
            {'turn_index': 1, 'start': 0, 'end': 2, 'state_hash': 's_fork', 'page_type': 'product_detail'},
            {'turn_index': 2, 'start': 2, 'end': 4, 'state_hash': 's_a', 'page_type': 'product_detail'},
            {'turn_index': 3, 'start': 4, 'end': 6, 'state_hash': 's_b', 'page_type': 'product_detail'},
            {'turn_index': 4, 'start': 6, 'end': 8, 'state_hash': 's_c', 'page_type': 'product_detail'},
            {'turn_index': 5, 'start': 8, 'end': 10, 'state_hash': 's_d', 'page_type': 'product_detail'},
        ]},
    ]
    out, metrics = compute_gigpo_advantages(
        ep_adv, rew, mask, ['u_loop', 'u_loop'], shopping, gamma=0.95, step_weight=1.0
    )
    assert metrics['gigpo/nonhome_anchor_groups'] == 1.0
    assert out[0, 0].item() > 0.08  # decisive finish rewarded
    assert out[1, 0].item() < -0.08  # looping branch penalized


def test_v10_gigpo_hydra_config_and_diagnostics_verifier(monkeypatch, tmp_path):
    from omegaconf import OmegaConf
    from scripts import check_grpo_runtime, train_grpo
    from scripts.check_grpo_config import compose_training_config
    from shopping_grpo.training.grpo.profiles import validate_profile_config, validate_profile_environment

    assert 'v10_gigpo' in ARM_PRESETS
    plan = read(V9 / 'plan.json')
    raw_cli = v9_cli(REPO, V9, plan, 'v10-gigpo-check', 5400, 'pilot', arm_preset='v10_gigpo')
    measured = add_measurement(raw_cli, tmp_path / 'session', '/tmp/v10-pypath')
    measured = [
        'ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=v10_gigpo_hook.install'
        if item == 'ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=grpo_smoke_probe.install'
        else item
        for item in measured
    ]
    measured.append(
        '++ray_kwargs.ray_init.runtime_env.env_vars.SHOPPING_GIGPO_LOG_PATH='
        + json.dumps(str(tmp_path / 'session/gigpo-diagnostics.jsonl'))
    )

    command, env, _ = train_grpo.plan_command(train_grpo.parse_args(measured))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cfg = compose_training_config(command[5:])
    resolved = OmegaConf.to_container(cfg, resolve=True)
    validate_profile_config(resolved, 'baseline')
    validate_profile_environment(env, 'baseline')
    check_grpo_runtime.validate_non_thinking(resolved)
    check_grpo_runtime.validate_training_memory_budget(cfg)
    check_grpo_runtime.validate_recovery_protocol(cfg)

    env_vars = resolved['ray_kwargs']['ray_init']['runtime_env']['env_vars']
    for key, expected in (
        ('SHOPPING_GIGPO_ENABLE', 'true'),
        ('SHOPPING_GIGPO_GAMMA', '0.95'),
        ('SHOPPING_GIGPO_STEP_WEIGHT', '1.0'),
        ('SHOPPING_GIGPO_NORM_BY_STD', 'false'),
        ('SHOPPING_GIGPO_EXCLUDE_STEP0', 'false'),
        ('SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO', 'true'),
    ):
        assert env_vars[key] == expected
        assert type(env_vars[key]) is str
    assert resolved['ray_kwargs']['ray_init']['runtime_env']['worker_process_setup_hook'] == 'v10_gigpo_hook.install'

    # Diagnostics verifier contract
    log = tmp_path / 'gigpo-diagnostics.jsonl'
    log.write_text(
        '\n'.join(
            json.dumps({
                'event': 'gigpo_advantage_step',
                'step': i,
                'metrics': {
                    'gigpo/alignment_mismatches': 0.0,
                    'gigpo/rows_missing_anchors': 0.0,
                    'gigpo/step0_anchor_groups': 2.0,
                    'gigpo/nonhome_anchor_groups': 3.0,
                    'gigpo/active_turns': 12.0,
                    'gigpo/nonhome_active_turns': 8.0,
                    'gigpo/total_turns': 20.0,
                    'gigpo/sign_flips': 1.0,
                    'gigpo/step_adv_abs_mean': 0.31,
                },
            })
            for i in (1, 2)
        ) + '\n',
        encoding='utf-8',
    )
    verified = verify_gigpo_diagnostics(log, 2)
    assert verified['status'] == 'GIGPO_STEP_ADVANTAGE_VERIFIED'
    assert verified['total_nonhome_anchor_groups'] == 6
    assert verified['alignment_mismatches'] == 0

"""V9 CPU regression suite: nonblocking admission, native policy failure 0.0, SDK V6 patch & bundle."""
import ast
import asyncio
from copy import deepcopy
from enum import Enum
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import types
from unittest.mock import patch

import pytest

from full_checkpoint import read, sha
from launch import verify_payload
from shopping_grpo.environment.approved_tasks import REWARDS
from shopping_grpo.training.grpo.adapter.runtime import (
    NATIVE_POLICY_FAILURE_REASONS,
    current_environment,
    current_runtime_state,
    make_runtime_state,
    reward_breakdown,
)
from shopping_grpo.training.grpo.adapter.tools import ShopSimulatorTool
from shopping_grpo.training.grpo.dynamic_sampling import (
    extract_shopping_group_signals,
    select_reward_varying_groups,
)
from shopping_grpo.training.grpo.group_quota import (
    quota_settings,
    select_nonblocking_quota_groups,
)
from v9_ablation import cli as v9_cli, validate_smoke_proof, verify_nonblocking_updates
from v9_patch_source import apply_unified, build_sources as v6_sources, digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'upstream'
V8 = HERE / 'ready-wait-v8'
V9 = HERE / 'ready-v9'


def _quota_cfg(**overrides):
    eq = {
        'enable': True,
        'ordinary': 1,
        'recovery': 1,
        'max_total_generation_batches': 200,
        'retain_same_policy_pending': True,
        'deficit_only_generation': False,
        'allow_flexible_fill': True,
    }
    eq.update(overrides)
    return {
        'data': {'train_batch_size': 2, 'seed': 42},
        'trainer': {'resume_mode': 'disable', 'total_epochs': 1},
        'shopping_dynamic_sampling': {'enable': True, 'effective_quota': eq},
    }


def _group(kinds, values=None, invalid=None):
    uids = [str(i) for i in range(len(kinds)) for _ in range(4)]
    rewards = [v for i in range(len(kinds)) for v in (values or [[0.0, 1.0, 0.0, 1.0]] * len(kinds))[i]]
    _, stats = select_reward_varying_groups(uids, rewards, sampling_invalid=invalid)
    metadata = [
        {'task_id': i, 'task_family': 'native' if k == 'ordinary' else 'approved_recovery_v1', 'split': 'train'}
        for i, k in enumerate(kinds) for _ in range(4)
    ]
    return stats, metadata


def test_v9_quota_settings_validation():
    parsed = quota_settings(_quota_cfg())
    assert parsed['allow_flexible_fill'] is True
    assert parsed['retain_pending'] is True
    assert parsed['deficit_only'] is False

    with pytest.raises(ValueError, match='flexible nonblocking'):
        quota_settings(_quota_cfg(retain_same_policy_pending=False))
    with pytest.raises(ValueError, match='flexible nonblocking'):
        quota_settings(_quota_cfg(deficit_only_generation=True))
    with pytest.raises(ValueError, match='boolean'):
        quota_settings(_quota_cfg(allow_flexible_fill='true'))


def test_nonblocking_prefers_diversity_and_allows_single_family_fill():
    stats, meta = _group(['recovery', 'recovery', 'ordinary'])
    uids, after, diag = select_nonblocking_quota_groups(
        stats, meta, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 0}, 4,
    )
    assert uids == ['0', '2'] and after == {'ordinary': 1, 'recovery': 1}
    assert diag['quota_overflow_discarded'] == {'recovery': 1}

    stats, meta = _group(['recovery', 'recovery'])
    uids, after, diag = select_nonblocking_quota_groups(
        stats, meta, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 0}, 4,
    )
    assert uids == ['0', '1'] and after == {'ordinary': 0, 'recovery': 2}
    assert diag['ordinary_hard_minimum'] == 0 and diag['mode'] == 'nonblocking_preference'

    stats, meta = _group(['recovery', 'ordinary'])
    uids, after, _ = select_nonblocking_quota_groups(
        stats, meta, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 1}, 4,
        policy_version=3, pending_policy_version=3, pending_uids=['prior-uid'],
    )
    assert uids == ['1'] and after == {'ordinary': 1, 'recovery': 1}

    stats, meta = _group(['recovery'])
    uids, after, _ = select_nonblocking_quota_groups(
        stats, meta, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 1}, 4,
        policy_version=3, pending_policy_version=3, pending_uids=['prior-uid'],
    )
    assert uids == ['0'] and after == {'ordinary': 0, 'recovery': 2}


@pytest.mark.parametrize('damage', ['stale', 'missing_ver', 'dup_uid', 'partial', 'validation', 'invalid_kept'])
def test_nonblocking_guards_reject_corrupt_state(damage):
    stats, meta = _group(['recovery'])
    kwargs = {'policy_version': 1, 'pending_policy_version': 1, 'pending_uids': ['old']}
    if damage == 'stale':
        kwargs['pending_policy_version'] = 0
    if damage == 'missing_ver':
        kwargs['pending_policy_version'] = None
    if damage == 'dup_uid':
        kwargs['pending_uids'] = ['0']
    if damage == 'partial':
        stats['groups'][0]['indices'] = (0, 1, 2)
    if damage == 'validation':
        meta[0]['split'] = 'validation'
    if damage == 'invalid_kept':
        stats['groups'][0]['sampling_invalid'] = True
    with pytest.raises(ValueError):
        select_nonblocking_quota_groups(
            stats, meta, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 1}, 4, **kwargs,
        )


@pytest.mark.parametrize('reason', sorted(NATIVE_POLICY_FAILURE_REASONS))
def test_native_policy_failure_as_zero_flag_preserves_default_and_rescues_signal(reason):
    state = make_runtime_state(8653, 35)
    state.update(terminate=True, termination_reason=reason, error=reason, infrastructure_invalid=False)

    legacy = reward_breakdown(state)
    assert legacy['sampling_invalid'] is True
    assert legacy['infrastructure_invalid'] is True
    assert legacy['reward_unverifiable'] is True

    rescued = reward_breakdown(state, policy_failure_as_zero=True)
    assert rescued['total'] == 0.0 and rescued['terminal_utility'] == 0.0
    assert rescued['sampling_invalid'] is False
    assert rescued['infrastructure_invalid'] is False
    assert rescued['reward_unverifiable'] is False
    assert rescued['native_policy_failure'] is True
    assert rescued['native_reward_status'] == f'policy_failure:{reason}'

    # Together with a gold sibling, the whole n=4 group now yields valid GRPO variance.
    infos = [
        {'infrastructure_invalid': False, 'reward_unverifiable': False, 'overlong': False,
         'reward': {'terminal_utility': 1.0, 'purchase_success': 1.0, 'sampling_invalid': False}},
        {'infrastructure_invalid': False, 'reward_unverifiable': False, 'overlong': False,
         'reward': {'terminal_utility': 1.0, 'purchase_success': 1.0, 'sampling_invalid': False}},
        {'infrastructure_invalid': False, 'reward_unverifiable': False, 'overlong': False,
         'reward': {'terminal_utility': 1.0, 'purchase_success': 1.0, 'sampling_invalid': False}},
        {'infrastructure_invalid': False, 'reward_unverifiable': False, 'overlong': False, 'reward': rescued},
    ]
    utilities, success, invalid, reasons = extract_shopping_group_signals(infos)
    indices, stats = select_reward_varying_groups(
        ['g1'] * 4, utilities, terminal_utilities=utilities, purchase_success=success,
        sampling_invalid=invalid, sampling_invalid_reasons=reasons,
    )
    assert indices == [0, 1, 2, 3] and stats['groups'][0]['kept'] is True


def test_unverifiable_price_and_real_infra_errors_remain_strictly_invalid_under_v9():
    # 1. Native terminal reward_unverifiable (e.g. effective_price_axis_unselected) must stay dropped.
    unverifiable = make_runtime_state(20206, 35)
    unverifiable.update(
        done=True, terminate=True, termination_reason='reward_unverifiable',
        terminal_result={'done': True, 'over': True}, final_reward=0.0,
        reward_version='shopsimulator-reward-v3', reward_type='reward_unverifiable',
        reward_valid=False, reward_unverifiable=True,
        reward_detail={'hard_gates': {'budget': {'passed': False}}, 'weighted_score': 0.0,
                       'evidence_coverage': 0.0, 'dimension_scores': {}},
    )
    bd = reward_breakdown(unverifiable, policy_failure_as_zero=True)
    assert bd['sampling_invalid'] is True and bd['reward_unverifiable'] is True
    assert bd['infrastructure_invalid'] is False and bd['native_policy_failure'] is False

    # 2. Real infrastructure error (e.g. context/response budget or tool_error) must stay dropped.
    for reason in ('context_hard_limit_exceeded', 'response_budget_exhausted', 'tool_error:RuntimeError:boom'):
        infra = make_runtime_state(783, 35)
        infra.update(terminate=True, termination_reason=reason, error=reason, infrastructure_invalid=True)
        bd_infra = reward_breakdown(infra, policy_failure_as_zero=True)
        assert bd_infra['sampling_invalid'] is True and bd_infra['infrastructure_invalid'] is True

    # 3. Approved recovery task keeps its contract policy_failure reward (-0.7).
    rec = make_runtime_state(23421, 35)
    rec.update(
        terminate=True, termination_reason='too_many_guard_rejections',
        error='too_many_guard_rejections', infrastructure_invalid=False,
        task_contract={
            'version': 'approved-recovery-reward-v1',
            'registry_sha256': '0' * 64,
            'task_id': 23421,
            'case_id': 'c1/neither',
        },
    )
    bd_rec = reward_breakdown(rec, policy_failure_as_zero=True)
    assert bd_rec['total'] == REWARDS['policy_failure'] == -0.7
    assert bd_rec['sampling_invalid'] is False


def _load_agent_loop_without_ray():
    parent = types.ModuleType('verl.experimental.agent_loop.tool_agent_loop')
    parent.AgentState = Enum('AgentState', {'TERMINATED': 'terminated'})

    class Parent:
        def __init__(self, *a, **kw):
            self.max_tool_response_length = 65536
            self.response_length = 8192

        async def run(self, *a, **kw):
            return types.SimpleNamespace(extra_fields={}, reward_score=None, response_ids=[1, 2, 3])

    parent.ToolAgentLoop = Parent
    source = REPO / 'src/shopping_grpo/training/grpo/adapter/agent_loop.py'
    spec = importlib.util.spec_from_file_location('v9_agent_loop_fixture', source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {parent.__name__: parent}):
        spec.loader.exec_module(module)
    return module


def _run_coro(coro):
    """Drive a pure-CPU coroutine without opening a Windows loopback socketpair."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError('unexpected pending await in synchronous unit test')


def test_agent_loop_env_flag_and_bounded_rejected_tool_diagnostics(monkeypatch):
    module = _load_agent_loop_without_ray()

    class NonterminalSession:
        def __init__(self, **kw):
            self.trace_target = None

        async def start(self, task):
            return make_runtime_state(task, 35)

        async def close(self):
            pass

    module.ShopSimulatorSession = NonterminalSession

    monkeypatch.delenv('SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO', raising=False)
    loop_off = module.ShoppingToolAgentLoop(reward_mode='constraint_aware')
    assert loop_off.native_policy_failure_as_zero is False
    out_off = _run_coro(loop_off.run({}, extra_info={'task_id': 19581}))
    assert out_off.extra_fields['shopping']['reward']['sampling_invalid'] is True
    assert out_off.extra_fields['shopping']['native_policy_failure_as_zero'] is False

    monkeypatch.setenv('SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO', 'true')
    loop_on = module.ShoppingToolAgentLoop(reward_mode='constraint_aware')
    assert loop_on.native_policy_failure_as_zero is True
    out_on = _run_coro(loop_on.run({}, extra_info={'task_id': 19581}))
    assert out_on.reward_score == 0.0
    assert out_on.extra_fields['shopping']['reward']['sampling_invalid'] is False
    assert out_on.extra_fields['shopping']['reward']['native_policy_failure'] is True
    assert out_on.extra_fields['shopping']['native_policy_failure_as_zero'] is True
    assert out_on.extra_fields['shopping']['native_reward_status'] == 'policy_failure:assistant_finished_without_environment_done'
    assert out_on.extra_fields['shopping']['parent_loop_stop_context'] == {
        'steps': 0, 'max_steps': 35, 'response_tokens': 3, 'response_length_limit': 8192,
    }

    # Verify ShopSimulatorTool records bounded rejected_tool_calls (max 5) and triggers guard exhaustion.
    tool = ShopSimulatorTool({}, {'function': {'name': 'click'}})
    state = make_runtime_state(8653, 35)
    state['latest_observation'] = 'Page: search_results\nButtons: [search]'
    tok_env = current_environment.set(object())
    tok_state = current_runtime_state.set(state)
    try:
        for idx in range(3):
            _run_coro(tool.execute(f'id-{idx}', {'button': f'missing_{idx}'}))
    finally:
        current_environment.reset(tok_env)
        current_runtime_state.reset(tok_state)
    assert state['termination_reason'] == 'too_many_guard_rejections'
    assert state['infrastructure_invalid'] is False
    assert len(state['rejected_tool_calls']) == 3
    assert all(r['tool'] == 'click' and r['reason'] for r in state['rejected_tool_calls'])


def test_v6_sdk_patch_integrity_upgrade_restore_and_exec(tmp_path, monkeypatch):
    original, v5, v6 = v6_sources()
    spec = importlib.util.spec_from_file_location('v9_patcher', REPO / 'scripts/apply_verl_dynamic_sampling_patch.py')
    patcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patcher)

    assert digest(v6) == patcher.EXPECTED_PATCHED_SHA256
    assert patcher.PATCH_MARKER == 'SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V6'
    assert patcher.PATCH_MARKER in v6
    patch_text = (REPO / 'patches/verl-0.8.0-shopping-dynamic-sampling.patch').read_text(encoding='utf-8')
    assert apply_unified(original, patch_text) == v6

    # Verify reward/advantage math call sites remain identical to V5.
    names = {'compute_advantage', 'extract_reward', 'apply_bypass_mode', 'select_reward_varying_groups'}
    def calls(src):
        return [
            ast.dump(n, include_attributes=False)
            for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names
        ]
    assert calls(v5) == calls(v6)

    # Verify real V5 -> V6 patch upgrade & restore using system patch.
    git_patch = Path('C:/Program Files/Git/usr/bin/patch.exe')
    program = str(git_patch) if git_patch.exists() else shutil.which('patch')
    if program:
        monkeypatch.setattr(patcher.shutil, 'which', lambda _: program)
        target = tmp_path / 'ray_trainer.py'
        target.write_text(v5, encoding='utf-8', newline='\n')
        Path(str(target) + patcher.BACKUP_SUFFIX).write_text(original, encoding='utf-8', newline='\n')
        patcher.apply_patch(target)
        assert target.read_text(encoding='utf-8') == v6
        patcher.restore_patch(target)
        assert target.read_text(encoding='utf-8') == original

    # Execute actual V6 pre-update quota invariant block from parsed AST.
    tree = ast.parse(v6)
    candidates = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == 'effective_quota'
        and 'nonblocking group quota total not met' in ast.unparse(n)
    ]
    block = min(candidates, key=lambda n: len(ast.unparse(n)))
    metrics = {}
    env = {
        'effective_quota': {'allow_flexible_fill': True, 'targets': {'ordinary': 1, 'recovery': 1}},
        'quota_accepted': {'ordinary': 0, 'recovery': 2},
        'dynamic_target_prompts': 2,
        'metrics': metrics,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[block], type_ignores=[])), 'v6-guard-ok', 'exec'), env)
    assert metrics == {'quota/trained_ordinary': 0, 'quota/trained_recovery': 2}

    bad_env = dict(env, quota_accepted={'ordinary': 0, 'recovery': 1}, metrics={})
    with pytest.raises(RuntimeError, match='nonblocking group quota total'):
        exec(compile(ast.fix_missing_locations(ast.Module(body=[block], type_ignores=[])), 'v6-guard-bad', 'exec'), bad_env)


def test_v9_verifier_accepts_flexible_families_and_counts_rescued_rollouts(tmp_path):
    def make_rollouts(uid, tid, recovery, rescued_last=False):
        rows = []
        for idx in range(4):
            row = {
                'uid': uid, 'rollout_index': idx, 'task_id': tid,
                'task_contract': {'case_id': 'pair1/neither'} if recovery else None,
                'reward': {'native_policy_failure': bool(rescued_last and idx == 3)},
            }
            rows.append(row)
        return rows

    lines = [
        {'event': 'generation_batch', 'global_step': 1},
        {
            'event': 'optimizer_step', 'global_step': 1,
            'metrics': {'quota/trained_ordinary': 0, 'quota/trained_recovery': 2},
            'rollouts': make_rollouts('u1', 23421, True) + make_rollouts('u2', 23422, True),
        },
        {
            'event': 'optimizer_step', 'global_step': 2,
            'metrics': {'quota/trained_ordinary': 1, 'quota/trained_recovery': 1},
            'rollouts': make_rollouts('u3', 8653, False, rescued_last=True) + make_rollouts('u4', 23423, True),
        },
    ]
    (tmp_path / 'training_diagnostics.jsonl').write_text(
        '\n'.join(json.dumps(x) for x in lines) + '\n', encoding='utf-8',
    )
    res = verify_nonblocking_updates(tmp_path, required_updates=2)
    assert res['status'] == 'ACTUAL_NONBLOCKING_UPDATES_VERIFIED'
    assert res['optimized_groups'] == {'ordinary': 1, 'recovery': 3}
    assert res['native_policy_failure_zero_rollouts_trained'] == 1


@pytest.mark.parametrize('mode,steps,cap,warmup', [('smoke', 2, 12, 0.0), ('pilot', 40, 200, 0.05)])
def test_v9_bundle_and_hydra_config_compose_cleanly(monkeypatch, mode, steps, cap, warmup):
    assert V9.is_dir(), 'run build_v9_bundle.py before delivery checks'
    plan = read(V9 / 'plan.json')
    old = read(V8 / 'plan.json')
    verify_payload(V9, plan)
    verify_payload(V8, old)

    assert plan['model'] == old['model']
    assert plan['data_counts'] == old['data_counts']
    assert plan['evaluation_protocol_sha256'] == old['evaluation_protocol_sha256']
    assert plan['evaluation_protocol_ids'] == old['evaluation_protocol_ids']
    for name, value in old['files'].items():
        if name.startswith(('data/', 'eval_workspace/', 'baseline/')):
            assert sha(V9 / name) == value

    from omegaconf import OmegaConf
    from scripts import check_grpo_runtime, train_grpo
    from scripts.check_grpo_config import compose_training_config
    from shopping_grpo.training.grpo.profiles import validate_profile_config, validate_profile_environment

    command, env, _ = train_grpo.plan_command(
        train_grpo.parse_args(v9_cli(REPO, V9, plan, 'planning-v9', 1500, mode))
    )
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cfg = compose_training_config(command[5:])
    resolved = OmegaConf.to_container(cfg, resolve=True)

    check_grpo_runtime.validate_non_thinking(resolved)
    check_grpo_runtime.validate_training_memory_budget(cfg)
    validate_profile_config(resolved, 'baseline')
    validate_profile_environment(env, 'baseline')
    q = quota_settings(resolved)
    assert q['allow_flexible_fill'] is True and q['retain_pending'] is True and q['deficit_only'] is False
    assert q['max_total_generation_batches'] == cap

    assert resolved['trainer']['total_training_steps'] == steps
    assert resolved['trainer']['save_freq'] == steps
    assert resolved['trainer']['max_actor_ckpt_to_keep'] == 1
    assert resolved['actor_rollout_ref']['actor']['optim']['lr'] == 1.0e-5
    assert resolved['actor_rollout_ref']['actor']['optim']['lr_warmup_steps_ratio'] == warmup
    assert resolved['actor_rollout_ref']['actor']['kl_loss_coef'] == 0.01
    assert resolved['actor_rollout_ref']['rollout']['max_num_seqs'] == 4
    assert resolved['actor_rollout_ref']['rollout']['agent']['num_workers'] == 4
    assert resolved['ray_kwargs']['ray_init']['runtime_env']['env_vars']['SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO'] == 'true'

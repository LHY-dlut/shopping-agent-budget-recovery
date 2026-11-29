"""Whole-group quota tests, exact SDK hook execution and saved real evidence."""
import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import shutil
import sys
import types

import pytest

from shopping_grpo.training.grpo.dynamic_sampling import select_reward_varying_groups
from shopping_grpo.training.grpo.group_quota import (
    BalancedFamilySampler, family, make_balanced_sampler, quota_settings, select_quota_groups,
)
from waiting_patch_source import apply_unified, build_sources, digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'upstream'


def config():
    return {'data': {'train_batch_size': 2, 'seed': 42}, 'trainer': {'resume_mode': 'disable', 'total_epochs': 1},
            'shopping_dynamic_sampling': {'enable': True, 'effective_quota': {
                'enable': True, 'ordinary': 1, 'recovery': 1, 'max_total_generation_batches': 120}}}


def info(task_id, recovery=False):
    return {'task_id': task_id, 'task_family': 'approved_recovery_v1' if recovery else 'native', 'split': 'train'}


def groups(kinds, rewards=None, invalid=None):
    uids, metadata, values = [], [], []
    for i, kind in enumerate(kinds):
        uids += [str(i)] * 4
        metadata += [info(i, kind == 'recovery')] * 4
        values += (rewards or [[0, 1, 0, 1]] * len(kinds))[i]
    _, stats = select_reward_varying_groups(uids, values, sampling_invalid=invalid)
    return stats, metadata


def test_disabled_configuration_keeps_fifo_path_available():
    assert quota_settings({}) is None
    assert quota_settings({'shopping_dynamic_sampling': {'effective_quota': {'enable': False}}}) is None


@pytest.mark.parametrize('field,value', [('ordinary', 0), ('ordinary', True), ('recovery', 2),
                                       ('max_total_generation_batches', 0), ('max_total_generation_batches', 1.5)])
def test_invalid_quota_config_cannot_run(field, value):
    c = config(); c['shopping_dynamic_sampling']['effective_quota'][field] = value
    with pytest.raises(ValueError): quota_settings(c)


@pytest.mark.parametrize('damage', ['dynamic_off', 'resume', 'epochs', 'seed', 'generation_size'])
def test_unverified_execution_modes_rejected(damage):
    c = config()
    if damage == 'dynamic_off': c['shopping_dynamic_sampling']['enable'] = False
    if damage == 'resume': c['trainer']['resume_mode'] = 'auto'
    if damage == 'epochs': c['trainer']['total_epochs'] = 2
    if damage == 'seed': c['data']['seed'] = None
    if damage == 'generation_size': c['data']['gen_batch_size'] = 4
    with pytest.raises(ValueError): quota_settings(c)


def test_seeded_balanced_proposals_use_same_rows_without_tokenizing():
    metadata = [info(i) for i in range(997)] + [info(24000+i, True) for i in range(132)]
    class Dataset:
        dataframe = {'extra_info': metadata}
        def __getitem__(self, index): raise AssertionError('must not tokenize metadata')
    first = make_balanced_sampler(Dataset(), config())
    second = make_balanced_sampler(Dataset(), config())
    a, b = list(first), list(second)
    assert a == b and len(a) == 1128 and first.counts == {'ordinary': 997, 'recovery': 132}
    for i in range(0, len(a), 2):
        assert a[i] != a[i+1]
        assert {family(metadata[j]) for j in a[i:i+2]} == {'ordinary', 'recovery'}
    assert len([j for j in a if j >= 997]) == 564
    assert len(set(j for j in a if j >= 997)) == 132
    c = config(); c['data']['seed'] = 43
    assert a != list(make_balanced_sampler(Dataset(), c))


def test_sampler_cursor_reload_matches_remaining_schedule_but_does_not_certify_trainer_resume():
    metadata = [info(i) for i in range(8)] + [info(20+i, True) for i in range(3)]
    a = BalancedFamilySampler(metadata, {'ordinary': 1, 'recovery': 1}, 42)
    it = iter(a); next(it); next(it)
    state = a.state_dict()
    b = BalancedFamilySampler(metadata, a.targets, 42); b.load_state_dict(state)
    assert list(it) == list(b)
    c = BalancedFamilySampler(metadata, a.targets, 43)
    with pytest.raises(ValueError): c.load_state_dict(state)


@pytest.mark.parametrize('damage', ['duplicate', 'validation', 'unknown', 'missing_family', 'empty_pool'])
def test_proposal_pool_rejects_invalid_or_protected_metadata(damage):
    metadata = [info(1), info(2, True)]
    if damage == 'duplicate': metadata[1]['task_id'] = 1
    if damage == 'validation': metadata[1]['split'] = 'validation'
    if damage == 'unknown': metadata[1]['task_family'] = 'anything'
    if damage == 'missing_family': metadata[1].pop('task_family')
    if damage == 'empty_pool': metadata = metadata[:1]
    with pytest.raises(ValueError): BalancedFamilySampler(metadata, {'ordinary': 1, 'recovery': 1}, 42)


def test_only_filtered_complete_groups_fill_each_quota_and_no_borrowing():
    stats, metadata = groups(['ordinary', 'ordinary', 'recovery'])
    original = deepcopy((stats, metadata))
    uids, counts, diag = select_quota_groups(stats, metadata, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 0}, 4)
    assert uids == ['0', '2'] and counts == {'ordinary': 1, 'recovery': 1}
    assert diag['quota_overflow_discarded'] == {'ordinary': 1}
    assert (stats, metadata) == original
    stats, metadata = groups(['ordinary', 'ordinary'])
    uids, counts, _ = select_quota_groups(stats, metadata, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 0}, 4)
    assert uids == ['0'] and counts == {'ordinary': 1, 'recovery': 0}


@pytest.mark.parametrize('rewards,invalid', [([[1]*4, [1]*4], None), ([[0,1,0,1]]*2, [False]*4+[False,True,False,False])])
def test_constant_or_invalid_recovery_is_never_used_to_fill_quota(rewards, invalid):
    stats, metadata = groups(['ordinary', 'recovery'], rewards, invalid)
    _, counts, _ = select_quota_groups(stats, metadata, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 0}, 4)
    assert counts['recovery'] == 0


def test_pending_ordinary_can_be_joined_only_with_current_window_recovery():
    stats, metadata = groups(['ordinary'])
    _, counts, _ = select_quota_groups(stats, metadata, {'ordinary': 1, 'recovery': 1}, {'ordinary': 0, 'recovery': 0}, 4)
    stats, metadata = groups(['recovery'])
    _, after, _ = select_quota_groups(stats, metadata, {'ordinary': 1, 'recovery': 1}, counts, 4)
    assert after == {'ordinary': 1, 'recovery': 1}


@pytest.mark.parametrize('damage', ['partial', 'mixed_task', 'mixed_family', 'duplicate_index', 'bad_counter'])
def test_alignment_and_partial_group_guards(damage):
    stats, metadata = groups(['ordinary', 'recovery'])
    counts = {'ordinary': 0, 'recovery': 0}
    if damage == 'partial': stats['groups'][0]['indices'] = (0, 1, 2)
    if damage == 'mixed_task': metadata[1] = info(99)
    if damage == 'mixed_family': metadata[1] = info(0, True)
    if damage == 'duplicate_index': stats['groups'][0]['indices'] = (0, 0, 1, 2)
    if damage == 'bad_counter': counts['recovery'] = 2
    with pytest.raises(ValueError): select_quota_groups(stats, metadata, {'ordinary': 1, 'recovery': 1}, counts, 4)


def test_exact_pinned_patch_and_real_sampler_branch_execute_without_engines():
    original, parent, current = build_sources()
    patcher_spec = importlib.util.spec_from_file_location('quota_patcher', REPO/'scripts/apply_verl_dynamic_sampling_patch.py')
    patcher = importlib.util.module_from_spec(patcher_spec); patcher_spec.loader.exec_module(patcher)
    assert digest(current) == patcher.EXPECTED_PATCHED_SHA256
    assert apply_unified(original, (REPO/'patches/verl-0.8.0-shopping-dynamic-sampling.patch').read_text(encoding='utf-8')) == current
    tree = ast.parse(current)
    method = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == 'RayPPOTrainer'
                  for n in c.body if isinstance(n, ast.FunctionDef) and n.name == '_create_dataloader')
    hook = next(n for n in method.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'quota_settings(self.config) is not None')
    function = ast.parse('def select_sampler(self, train_sampler=None):\n return train_sampler').body[0]
    function.body.insert(0, hook)
    env = {'quota_settings': quota_settings, 'make_balanced_sampler': make_balanced_sampler,
           'create_rl_sampler': lambda *args: 'unchanged-native-random-sampler'}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), 'actual-pinned-sampler-hook', 'exec'), env)
    class Config(dict):
        def __getattr__(self,key): return self[key]
    c = Config(config()); c['data'] = Config(c['data'])
    dataset = types.SimpleNamespace(dataframe={'extra_info': [info(1), info(2, True)]})
    obj = types.SimpleNamespace(config=c, train_dataset=dataset)
    assert isinstance(env['select_sampler'](obj), BalancedFamilySampler)
    DefaultSampler = type('RandomSampler', (), {'__module__': 'torchdata.stateful_dataloader.sampler'})
    native = DefaultSampler(); native.data_source = dataset
    assert isinstance(env['select_sampler'](obj, native), BalancedFamilySampler)
    with pytest.raises(ValueError): env['select_sampler'](obj, object())
    c['shopping_dynamic_sampling']['effective_quota']['enable'] = False
    assert env['select_sampler'](obj) == 'unchanged-native-random-sampler'


def test_sdk_patch_keeps_rewards_loss_and_advantage_math_and_resets_pending_groups():
    _, parent, current = build_sources()
    fit = current.split('    def fit(self):', 1)[1]
    assert fit.count('quota_accepted = {"ordinary": 0, "recovery": 0}') == 3
    assert 'quota_generation_cap' in fit and 'no extra update' in fit
    # Exact parsed statement equality for every old optimization/reward/math call.
    names = ('compute_advantage', 'extract_reward', 'apply_bypass_mode', 'select_reward_varying_groups')
    def calls(source):
        return [ast.dump(n, include_attributes=False) for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names]
    assert calls(parent) == calls(current)


def test_patch_upgrade_is_idempotent_and_failure_restores_executed_v3(tmp_path, monkeypatch):
    original, parent, current = build_sources()
    spec = importlib.util.spec_from_file_location('quota_patch_guard', REPO/'scripts/apply_verl_dynamic_sampling_patch.py')
    patcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(patcher)
    target = tmp_path/'ray_trainer.py'; target.write_text(parent, encoding='utf-8', newline='\n')
    Path(str(target)+patcher.BACKUP_SUFFIX).write_text(original, encoding='utf-8', newline='\n')
    monkeypatch.setattr(patcher.shutil, 'which', lambda name: 'fixture-patch')
    def write_current(*args, **kwargs): target.write_text(current, encoding='utf-8', newline='\n')
    monkeypatch.setattr(patcher.subprocess, 'run', write_current)
    patcher.apply_patch(target); patcher.apply_patch(target)
    assert target.read_text(encoding='utf-8') == current
    patcher.restore_patch(target); assert target.read_text(encoding='utf-8') == original
    target.write_text(parent, encoding='utf-8', newline='\n')
    def fail(*args, **kwargs): raise RuntimeError('patch failed')
    monkeypatch.setattr(patcher.subprocess, 'run', fail)
    with pytest.raises(RuntimeError): patcher.apply_patch(target)
    assert target.read_text(encoding='utf-8') == parent


def test_real_system_patch_binary_applies_and_restores_exact_pinned_source(tmp_path,monkeypatch):
    program=shutil.which('patch')
    git_patch=Path('C:/Program Files/Git/usr/bin/patch.exe')
    if sys.platform=='win32' and git_patch.is_file():
        program=str(git_patch)
    if program is None:
        pytest.skip('system patch unavailable; pure exact-hunk regression still runs')
    original,parent,current=build_sources()
    spec=importlib.util.spec_from_file_location('quota_real_patch',REPO/'scripts/apply_verl_dynamic_sampling_patch.py')
    patcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(patcher)
    monkeypatch.setattr(patcher.shutil,'which',lambda name:program)
    target=tmp_path/'中文 source'/'ray_trainer.py';target.parent.mkdir()
    target.write_text(original,encoding='utf-8',newline='\n')
    patcher.apply_patch(target)
    assert target.read_text(encoding='utf-8')==current
    patcher.apply_patch(target);patcher.restore_patch(target)
    assert target.read_text(encoding='utf-8')==original
    # A real V3 upgrade must also work using its untouched original backup.
    target.write_text(parent,encoding='utf-8',newline='\n')
    patcher.apply_patch(target);assert target.read_text(encoding='utf-8')==current


def test_missing_patch_file_cannot_destroy_previously_executed_v3(tmp_path,monkeypatch):
    original,parent,_=build_sources()
    spec=importlib.util.spec_from_file_location('quota_missing_patch',REPO/'scripts/apply_verl_dynamic_sampling_patch.py')
    patcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(patcher)
    target=tmp_path/'ray_trainer.py';target.write_text(parent,encoding='utf-8',newline='\n')
    Path(str(target)+patcher.BACKUP_SUFFIX).write_text(original,encoding='utf-8',newline='\n')
    monkeypatch.setattr(patcher,'PATCH_FILE',tmp_path/'missing.patch')
    with pytest.raises(RuntimeError,match='missing'):patcher.apply_patch(target)
    assert target.read_text(encoding='utf-8')==parent


def test_real_analysis_preserves_all_failure_rows_and_exact_effective_exposure():
    from analyze_pilot_failures import DEFAULT, audit
    result = audit(DEFAULT)
    assert len(result['failures']) == 48
    assert result['exposure']['optimizer_step']['ordinary/groups'] == 38
    assert result['exposure']['optimizer_step']['recovery/groups'] == 2
    assert result['filter_counts']['recovery']['reward_varying_eligible'] == 4
    assert result['provisional_groups_not_optimized'] == 6


@pytest.mark.parametrize('retain',[False,True])
def test_actual_pinned_reward_filter_window_skips_cleans_and_joins_aligned_groups(tmp_path,retain):
    import numpy as np
    import torch
    from shopping_grpo.training.grpo.dynamic_sampling import (
        append_training_diagnostic,build_rollout_diagnostics,extract_shopping_group_signals,
    )
    _,_,current=build_sources()
    tree=ast.parse(current)
    fit=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='fit')
    block=next(n for n in ast.walk(fit) if isinstance(n,ast.If)
        and isinstance(n.test,ast.Name) and n.test.id=='dynamic_sampling_enabled'
        and isinstance(n.body[0],ast.Assign) and ast.unparse(n.body[0].targets[0])=='seq_rewards')
    class Proto:
        def __init__(self,arrays,fields):self.batch=arrays;self.non_tensor_batch=fields;self.meta_info={}
        def select_idxs(self,indices):
            return Proto({k:v[indices] for k,v in self.batch.items()}, {k:v[indices] for k,v in self.non_tensor_batch.items()})
        @staticmethod
        def concat(batches):
            return Proto({k:torch.cat([b.batch[k] for b in batches]) for k in batches[0].batch},
                         {k:np.concatenate([b.non_tensor_batch[k] for b in batches]) for k in batches[0].non_tensor_batch})
    incoming=[]
    for generation in range(4):
        rewards=[0.,1.,0.,1.]+([0.]*4 if generation<3 else [0.,1.,0.,1.])
        shopping=[{'task_id':i//4,'infrastructure_invalid':False,
                   'reward':{'terminal_utility':value,'purchase_success':value>0}}
                  for i,value in enumerate(rewards)]
        fields={'uid':np.array([f'{generation}-o']*4+[f'{generation}-r']*4,dtype=object),
                'extra_info':np.array([info(0)]*4+[info(1,True)]*4,dtype=object),
                'shopping':np.array(shopping,dtype=object),'multi_modal_inputs':np.array([{}]*8,dtype=object)}
        tensor=torch.tensor(rewards).reshape(8,1)
        incoming.append((Proto({'attention_mask':torch.ones(8,1),'rm_scores':tensor},fields),tensor))
    slept=[];skipped=[]
    obj=types.SimpleNamespace(config=types.SimpleNamespace(trainer=types.SimpleNamespace(balance_batch=False)),
        checkpoint_manager=types.SimpleNamespace(sleep_replicas=lambda:slept.append(True)),global_steps=0)
    env=dict(np=np,torch=torch,json=__import__('json'),DataProto=Proto,self=obj,
        select_reward_varying_groups=select_reward_varying_groups,select_quota_groups=select_quota_groups,
        extract_shopping_group_signals=extract_shopping_group_signals,append_training_diagnostic=append_training_diagnostic,
        build_rollout_diagnostics=build_rollout_diagnostics,
        incoming=incoming,dynamic_sampling_enabled=True,effective_quota={'targets':{'ordinary':1,'recovery':1},'retain_pending':retain},
        quota_accepted={'ordinary':0,'recovery':0},quota_total_generation_batches=0,quota_pending_policy=None,quota_proposal=None,
        dynamic_target_prompts=2,dynamic_rollout_n=4,dynamic_accepted_batches=[],dynamic_accepted_prompts=0,
        dynamic_num_gen_batches=0,dynamic_generated_groups=0,dynamic_filtered_groups=0,
        dynamic_all_equal_groups=0,dynamic_all_zero_utility_groups=0,dynamic_all_purchase_success_groups=0,
        dynamic_no_purchase_success_groups=0,dynamic_sampling_invalid_groups=0,dynamic_generated_trajectories=0,
        dynamic_skipped_updates=0,dynamic_consecutive_skips=0,dynamic_reward_tolerance=1e-8,
        dynamic_max_gen_batches=3,dynamic_max_consecutive_skips=10,current_step=1,curr_step_profile=False,
        logger=types.SimpleNamespace(log=lambda **k:skipped.append(k)),metrics={},
        diagnostics_path=tmp_path/'fixture-native-block.jsonl')
    loop=ast.parse('for batch,reward_tensor in incoming:\n pass').body[0];loop.body=[block]
    reward_tree=ast.parse((HERE/'.deps/verl/trainer/ppo/reward.py').read_text(encoding='utf-8'))
    extract=next(n for n in reward_tree.body if isinstance(n,ast.FunctionDef) and n.name=='extract_reward')
    exec(compile(ast.fix_missing_locations(ast.Module(body=[extract],type_ignores=[])),'pinned-extract-reward','exec'),env)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[loop],type_ignores=[])),'actual-pinned-filter-window','exec'),env)
    assert env['dynamic_skipped_updates']==1 and len(slept)==1 and len(skipped)==1
    assert env['quota_accepted']=={'ordinary':0,'recovery':0} and env['dynamic_accepted_batches']==[]
    assert env['metrics']['quota/trained_ordinary']==env['metrics']['quota/trained_recovery']==1
    assert env['batch'].non_tensor_batch['uid'].tolist()==(['0-o'] if retain else ['3-o'])*4+['3-r']*4
    assert obj.global_steps==0 # readiness is not an optimizer update


def test_actual_sdk_generation_cap_raises_before_next_rollout(tmp_path):
    _,_,current=build_sources();tree=ast.parse(current)
    guard=next(n for n in ast.walk(tree) if isinstance(n,ast.If)
        and 'quota_total_generation_batches >=' in ast.unparse(n.test))
    events=[]
    env={'effective_quota':{'max_total_generation_batches':12},'quota_total_generation_batches':12,
         'append_training_diagnostic':lambda *a,**k:events.append((a,k)),
         'diagnostics_path':tmp_path/'unused','self':types.SimpleNamespace(global_steps=1)}
    with pytest.raises(RuntimeError,match='generation cap'):
        exec(compile(ast.fix_missing_locations(ast.Module(body=[guard],type_ignores=[])),'actual-native-cap','exec'),env)
    assert len(events)==1 and events[0][0][1]=='quota_generation_cap'

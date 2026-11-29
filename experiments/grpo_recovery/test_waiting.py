"""Policy-version and deficit tests, plus actual SDK code blocks and real log audit."""
import ast
from pathlib import Path
import json
import types

import pytest
import numpy as np
from shopping_grpo.training.grpo.group_quota import missing_proposal_indices,quota_settings
from waiting_patch_source import build_sources
from replay_waiting import replay

HERE=Path(__file__).resolve().parent
def info(tid,recovery=False):return {'task_id':tid,'task_family':'approved_recovery_v1' if recovery else 'native','split':'train'}


def test_deficit_spends_no_rollouts_on_filled_family():
    rows=[info(1),info(2,True)]
    indices,diag=missing_proposal_indices(rows,{'ordinary':1,'recovery':1},{'ordinary':0,'recovery':1},0,0)
    assert indices==[0] and diag['generated_prompts']==1 and rows[1]['task_family']=='approved_recovery_v1'
    indices,_=missing_proposal_indices(rows,{'ordinary':1,'recovery':1},{'ordinary':1,'recovery':0},2,2)
    assert indices==[1]


def test_old_policy_or_full_quota_cannot_generate():
    rows=[info(1),info(2,True)]
    with pytest.raises(ValueError,match='stale'):missing_proposal_indices(rows,{'ordinary':1,'recovery':1},{'ordinary':0,'recovery':1},1,0)
    with pytest.raises(ValueError,match='full'):missing_proposal_indices(rows,{'ordinary':1,'recovery':1},{'ordinary':1,'recovery':1},0,0)


def test_actual_sdk_skip_block_keeps_pending_without_incrementing_optimizer():
    _,_,source=build_sources();tree=ast.parse(source)
    block=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test).replace("'",'"')=='effective_quota and effective_quota.get("retain_pending", False)'
               and any(isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and getattr(x.value.func,'id','')=='append_training_diagnostic' for x in n.body))
    events=[];batch=object()
    env={'effective_quota':{'retain_pending':True},'append_training_diagnostic':lambda *a,**k:events.append(k),
         'diagnostics_path':None,'current_step':1,'quota_accepted':{'ordinary':0,'recovery':1},
         'self':types.SimpleNamespace(global_steps=0),'quota_pending_policy':0,'quota_total_generation_batches':3,
         'dynamic_num_gen_batches':3,'dynamic_accepted_batches':[batch],'dynamic_accepted_prompts':1}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[block],type_ignores=[])),'actual-sdk-wait','exec'),env)
    assert env['dynamic_accepted_batches']==[batch] and env['dynamic_accepted_prompts']==1
    assert env['quota_accepted']=={'ordinary':0,'recovery':1} and env['dynamic_num_gen_batches']==0
    assert env['self'].global_steps==0 and events[0]['policy_version']==0


def test_actual_sdk_rejects_stale_batch_before_concat():
    _,_,source=build_sources();tree=ast.parse(source)
    block=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and 'pending rollout weights' in ast.unparse(n))
    # Find the smallest quota-conditional block containing the invariant.
    candidates=[n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test).replace("'",'"')=='effective_quota and effective_quota.get("retain_pending", False)'
                and 'pending rollout weights' in ast.unparse(n)]
    block=min(candidates,key=lambda n:len(ast.unparse(n)))
    env={'effective_quota':{'retain_pending':True},'quota_pending_policy':0,'self':types.SimpleNamespace(global_steps=1),
         'dynamic_accepted_batches':[types.SimpleNamespace(meta_info={'quota_policy_version':0})]}
    with pytest.raises(RuntimeError,match='weights'):exec(compile(ast.fix_missing_locations(ast.Module(body=[block],type_ignores=[])),'actual-sdk-stale','exec'),env)


def test_real_failure_trace_is_preserved_and_replay_is_not_model_success():
    p=HERE/'checks/staged-gpu-20261128-37499/evidence/training/training_diagnostics.jsonl'
    old=replay(p,False);new=replay(p,True)
    assert old['scheduled_updates']==1 and new['scheduled_updates']==2
    assert new['candidate_batches']==old['candidate_batches']==12
    assert new['generated_groups_reused_from_recorded_stream']<old['generated_groups_reused_from_recorded_stream']
    assert new['not_a_new_model_run'] and 'not a prediction' in new['limitation']
    assert sum(json.loads(s)['event']=='optimizer_step' for s in p.read_text(encoding='utf-8').splitlines())==1


def test_reward_loss_calls_and_budget_literals_are_unchanged():
    from quota_patch_source import build_sources as v4
    _,_,before=v4();_,_,after=build_sources()
    names={'compute_advantage','extract_reward','apply_bypass_mode','select_reward_varying_groups'}
    def calls(src):return [ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(src))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in names]
    assert calls(before)==calls(after)
    assert 'quota_total_generation_batches >=' in after and 'dynamic_max_consecutive_skips' in after
    assert 'quota_pending_policy = None\n                        quota_accepted' in after

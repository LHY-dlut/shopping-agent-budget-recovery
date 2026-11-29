"""Train-log evidence and pure admission candidate; never model scores or GPU runs."""
from copy import deepcopy
from collections import Counter
from pathlib import Path
import json,math
import pytest
from audit_training_signal import classify,COHORTS
from audit_signal_capacity import capacity
from signal_admission import select_signal_groups
from shopping_grpo.training.grpo.dynamic_sampling import select_reward_varying_groups

HERE=Path(__file__).resolve().parent
AUDIT=HERE/'checks/signal-audit-local-20261129/native-certified/audit.json'


def group(kinds,values=None,invalid=None):
    uids=[str(i) for i in range(len(kinds)) for _ in range(4)]
    rewards=[v for i in range(len(kinds)) for v in (values or [[0,1,0,1]]*len(kinds))[i]]
    _,stats=select_reward_varying_groups(uids,rewards,sampling_invalid=invalid)
    metadata=[{'task_id':i,'task_family':'native' if k=='ordinary' else 'approved_recovery_v1','split':'train'}
              for i,k in enumerate(kinds) for _ in range(4)]
    return stats,metadata


def test_nonterminal_policy_does_not_mean_native_price_or_actual_infrastructure_failure():
    r={'done':False,'error':'too_many_guard_rejections','infrastructure_invalid':False,
       'reward_unverifiable':True,'reward':{'infrastructure_invalid':True}}
    before=deepcopy(r)
    assert classify(r)=='policy_guard_exhaustion' and r==before
    r['error']='assistant_finished_without_environment_done'
    assert classify(r)=='loop_ended_without_terminal_subreason_unrecorded'


def test_actual_four_groups_have_six_invalid_rollouts_with_distinct_origins():
    a=json.loads(AUDIT.read_text(encoding='utf-8'))
    assert a['task_bindings_checked']==997 and len(a['all_target_rollouts'])==16
    assert a['cause_counts']=={'native_terminal_hard_gate_unverifiable':3,'policy_guard_exhaustion':2,
                               'loop_ended_without_terminal_subreason_unrecorded':1}
    assert {r['task_id'] for r in a['unverifiable_rollouts']}=={20206,8653,783,19581}
    for row in a['unverifiable_rollouts']:
        assert row['saved_sampling_invalid'] is True
        if row['cause']=='native_terminal_hard_gate_unverifiable':
            assert row['cpu_price_resolution']['method']=='effective_price_axis_unselected'
            assert row['cpu_native_reward_detail']['reward_valid'] is False
        else:assert row['cpu_replay_terminal'] is None


def test_all_terminal_replay_rewards_match_saved_numbers_without_regrading():
    a=json.loads(AUDIT.read_text(encoding='utf-8'));rows=[r for r in a['all_target_rollouts'] if r['saved_done']]
    assert len(rows)==13
    assert all(math.isclose(r['saved_training_reward'],r['cpu_native_reward_detail']['reward'],abs_tol=1e-10) for r in rows)


def test_annotation_semicolon_candidate_is_evidence_only_not_fake_gold():
    a=json.loads(AUDIT.read_text(encoding='utf-8'));w=a['scripted_solubility_witnesses'][0]
    assert w['task_id']==19581
    candidate=w['unresolved_annotation_candidates'][0]
    assert candidate['stock_value']==candidate['annotated_value']+';'
    assert candidate['price_resolution']['price']==29
    assert candidate['native_cpu_witness']['terminal']['native_outcome']=='partial_alternative_purchase'
    assert w['proof']['terminal']['native_outcome']!='gold_purchase'


def test_whole_invalid_group_stays_rejected_even_if_three_siblings_valid():
    stats,metadata=group(['ordinary','recovery'],invalid=[False,False,True,False]+[False]*4)
    uids,after,_=select_signal_groups(stats,metadata,{'ordinary':0,'recovery':0})
    assert uids==['1'] and after=={'ordinary':0,'recovery':1}


def test_all_correct_groups_never_get_artificial_reward_differences():
    stats,metadata=group(['ordinary','recovery'],values=[[1,1,1,1],[0,1,0,1]])
    before=deepcopy((stats,metadata));uids,after,_=select_signal_groups(stats,metadata,{'ordinary':0,'recovery':0})
    assert uids==['1'] and (stats,metadata)==before


def test_two_recovery_groups_can_train_without_fabricated_ordinary_group():
    stats,metadata=group(['recovery','recovery'])
    uids,after,diag=select_signal_groups(stats,metadata,{'ordinary':0,'recovery':0})
    assert uids==['0','1'] and after=={'ordinary':0,'recovery':2}
    assert diag['ordinary_hard_minimum']==0 and diag['status']=='CPU_POLICY_CANDIDATE_ONLY'


def test_family_diversity_is_preferred_when_both_available():
    stats,metadata=group(['recovery','recovery','ordinary'])
    uids,after,_=select_signal_groups(stats,metadata,{'ordinary':0,'recovery':0})
    assert uids==['0','2'] and after=={'ordinary':1,'recovery':1}


def test_missing_family_is_preferred_but_not_required():
    stats,metadata=group(['recovery','ordinary'])
    uids,after,_=select_signal_groups(stats,metadata,{'ordinary':0,'recovery':1},
        pending_policy_version=0,pending_uids=['old'])
    assert uids==['1'] and after=={'ordinary':1,'recovery':1}


@pytest.mark.parametrize('damage',['stale','missing_version','reused_uid','partial','validation','invalid_kept'])
def test_candidate_keeps_integrity_and_same_policy_guards(damage):
    stats,metadata=group(['recovery'])
    kwargs={'pending_policy_version':0,'pending_uids':['old']}
    if damage=='stale':kwargs['pending_policy_version']=1
    if damage=='missing_version':kwargs['pending_policy_version']=None
    if damage=='reused_uid':kwargs['pending_uids']=['0']
    if damage=='partial':stats['groups'][0]['indices']=(0,1,2)
    if damage=='validation':metadata[0]['split']='validation'
    if damage=='invalid_kept':stats['groups'][0]['sampling_invalid']=True
    with pytest.raises(ValueError):select_signal_groups(stats,metadata,{'ordinary':0,'recovery':1},**kwargs)


def test_v8_saved_data_cannot_be_replayed_into_two_legal_batches():
    result=capacity(COHORTS['v8_smoke'])
    assert result['generated_groups']==13 and result['valid_groups']==2
    assert sum(r['nonblocking_two_group_capacity'] for r in result['by_recorded_policy'])==1
    assert 'not a sequence' in result['scope']


def test_native_filter_source_and_reward_sources_are_unchanged():
    from audit_training_signal import sha,REPO
    a=json.loads(AUDIT.read_text(encoding='utf-8'))
    for relative,value in a['source_sha256'].items():assert sha(REPO/relative)==value
    original=json.loads((HERE/'ready-wait-v8/ablation-lock.json').read_text())
    for relative,value in original['reward_sources_sha256'].items():assert sha(HERE.parents[1]/relative)==value
    protocol=HERE/'ready-wait-v8/eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'
    assert sha(protocol)==original['evaluation_protocol_sha256']

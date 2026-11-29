"""Saved training signals + native CPU replay; no model, Judge, training or remote access."""
from collections import Counter,defaultdict
from copy import deepcopy
import argparse,hashlib,json,sys,math
from pathlib import Path

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]/'upstream'
ENV=REPO/'environments/ShopSimulator/shop_env'
sys.path[:0]=[str(REPO/'src'),str(ENV),str(HERE.parent/'buy_switch_abstain_cpu'),str(HERE.parent/'ask_or_act_cpu')]
from web_agent_site.engine.variant_price import resolve_variant_price

V8=HERE/'checks/staged-v8-gpu-20261129-37499/evidence/training/training_diagnostics.jsonl'
COHORTS={
 'grpo20':HERE/'checks/gpu3h-20261128-28260/evidence/attempt-outputs/grpo20-20261128T043453-metadatafix/training_diagnostics.jsonl',
 'v7_smoke':HERE/'checks/staged-gpu-20261128-37499/evidence/training/training_diagnostics.jsonl',
 'v8_smoke':V8,
}
TARGETS={20206,8653,783,19581}

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def events(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def classify(rollout):
    """Cause taxonomy only; never rewrites sampling_invalid or numerical reward."""
    if rollout.get('infrastructure_invalid'):return 'infrastructure_failure'
    if not rollout.get('done') and rollout.get('error')=='too_many_guard_rejections':return 'policy_guard_exhaustion'
    if not rollout.get('done') and rollout.get('error')=='assistant_finished_without_environment_done':return 'loop_ended_without_terminal_subreason_unrecorded'
    if rollout.get('native_reward_unverifiable') and rollout.get('reward_type')=='reward_unverifiable':return 'native_terminal_hard_gate_unverifiable'
    if rollout.get('reward_unverifiable'):return 'unverifiable_origin_not_recorded'
    return 'not_unverifiable'


def signal_summary(path):
    counts=defaultdict(Counter);tasks=defaultdict(set)
    for event in events(path):
        if event['event'] not in {'generation_batch','optimizer_step'}:continue
        grouped=defaultdict(list)
        for row in event['rollouts']:grouped[row['uid']].append(row)
        for uid,rows in grouped.items():
            assert len(rows)==4
            family='recovery' if rows[0].get('task_contract') else 'ordinary'
            tasks[family].add(rows[0]['task_id'])
            if event['event']=='optimizer_step':counts[family]['optimized_groups']+=1;continue
            counts[family]['generated_groups']+=1
            group=next(g for g in event['groups'] if g['uid']==uid)
            counts[family]['eligible_groups' if group['kept'] else group['drop_reason']]+=1
            if group['drop_reason']=='constant_reward':
                if all(r['reward'].get('purchase_success') for r in rows):counts[family]['constant_all_purchase_success']+=1
            for row in rows:
                if row.get('reward_unverifiable'):counts[family]['origin/'+classify(row)]+=1
    return {'groups':{k:dict(v) for k,v in counts.items()},'unique_observed_train_task_ids':{k:sorted(v) for k,v in tasks.items()},
            'scope':'observational, correlated tasks/policies and different proposal schedules; not causal comparison'}


def audit(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    from runtime import start_server,episode
    from prepare_local import PRODUCTS
    assert sha(PRODUCTS)==read(HERE/'ready-wait-v8/plan.json')['catalog']['json_sha256']
    server,index=start_server()
    try:
        instructions=read(HERE/'data/ordinary-instructions.json')
        assert all(server.goals[r['task_id']]['instruction_text'].removeprefix('Instruction: ').strip()==r['instruction'] for r in instructions)
        train_ids=set(read(HERE/'data/manifest.json')['datasets']['train.parquet']['task_ids'])
        source=events(V8);target_rows=[];witnesses=[]
        for event in source:
            if event['event']!='generation_batch':continue
            for row in event['rollouts']:
                if row['task_id'] not in TARGETS:continue
                assert row['task_id'] in train_ids and row.get('task_contract') is None
                with episode(server,server.goals[row['task_id']]) as session:
                    for action in row['actions']:session.call(action['tool'],action['parameters'])
                    native=deepcopy(session.env.server.user_sessions[session.env.session])
                    detail=native.get('verbose_info') or {}
                    price=deepcopy(native.get('price_resolution'))
                    result={'task_id':row['task_id'],'uid':row['uid'],'rollout_index':row['rollout_index'],
                        'cause':classify(row),'saved_done':row['done'],'saved_error':row['error'],
                        'saved_reward_type':row['reward_type'],'native_unverifiable':row['native_reward_unverifiable'],
                        'breakdown_unverifiable':row['reward_unverifiable'],'saved_training_reward':row['reward']['training_reward'],
                        'saved_sampling_invalid':row['reward']['sampling_invalid'],'guard_rejections':row['guard_rejections'],
                        'guard_reasons':row['guard_rejection_reasons'],'actions':row['actions'],
                        'cpu_replay_terminal':session.terminal,'cpu_price_resolution':price,'cpu_native_reward_detail':detail,
                        'gold_asin':server.goals[row['task_id']]['asin'],
                        'replay_scope':'accepted tool actions only; rejected arguments/model text not saved, cannot reconstruct them'}
                    if row['done']:
                        assert detail.get('reward_type')==row['reward_type'],(row['task_id'],detail,row['reward_type'])
                        assert detail.get('reward_valid')==row['reward_valid']
                        assert math.isclose(float(detail['reward']),row['reward']['training_reward'],abs_tol=1e-10)
                    else:assert session.terminal is None
                    target_rows.append(result)
                if row['reward_type']=='gold_purchase' and row['reward_valid']:
                    witnesses.append({'task_id':row['task_id'],'actions':row['actions'],'cpu_terminal':target_rows[-1]['cpu_replay_terminal']})
        assert len(target_rows)==16
        logged_witness_ids={r['task_id'] for r in witnesses}
        assert logged_witness_ids=={20206,8653,783}
        scripted_witnesses=[]
        from web_agent_site.engine.variant_price import candidate_options_for_evaluation
        from web_agent_site.engine.reward_features import canonicalize_option_axis,normalize_option_text
        from runtime import witness
        for tid in sorted(TARGETS-logged_witness_ids):
            goal=server.goals[tid];product=server.product_item_dict[goal['asin']]
            options,resolution=candidate_options_for_evaluation(product,goal.get('required_options_by_key'))
            price=resolve_variant_price(product,options)
            offer={'asin':goal['asin'],'options':options,'price':price['price']}
            proof=witness(server,goal,offer) if resolution['status']=='pass' and price['status']=='pass' else None
            # Evidence search only: never change goal/catalog/reward normalization.
            annotated=[]
            for item in goal.get('unresolved_option_requirements',[]):
                required=item['value']
                matches=[(axis,entry) for axis,entries in (product.get('customization_options') or {}).items()
                         for entry in entries if normalize_option_text(entry['value']).rstrip(';；')==normalize_option_text(required).rstrip(';；')]
                if len(matches)==1:
                    axis,entry=matches[0];exact=dict(options)
                    exact={k:v for k,v in exact.items() if canonicalize_option_axis(k)!=canonicalize_option_axis(axis)}
                    exact[axis]=entry['value'];resolved=resolve_variant_price(product,exact)
                    annotated.append({'annotated_value':required,'stock_value':entry['value'],'axis':axis,
                        'match_rule':'unique trailing-semicolon candidate search only; reward unchanged',
                        'price_resolution':resolved,'native_cpu_witness':witness(server,goal,{'asin':goal['asin'],'options':exact,'price':resolved['price']}) if resolved['status']=='pass' else None})
            scripted_witnesses.append({'task_id':tid,'scope':'privileged CPU solubility witness; not model performance',
                                      'option_resolution':resolution,'price_resolution':price,'proof':proof,
                                      'unresolved_annotation_candidates':annotated,
                                      'warning':'partial_purchase is not a demand-satisfaction or gold-success witness'})
        invalid=[r for r in target_rows if r['cause']!='not_unverifiable']
        assert len(invalid)==6
        result={'schema':'training-signal-and-unverifiable-audit-v1','status':'LOCAL_NATIVE_CPU_REPLAY_COMPLETE',
            'model_load':'NOT_RUN','training':'NOT_RUN','task_bindings_checked':len(instructions),
            'catalog/index':index,'cohorts':{k:signal_summary(p) for k,p in COHORTS.items()},
            'unverifiable_rollouts':invalid,'all_target_rollouts':target_rows,'same_task_valid_purchase_witnesses':witnesses,
            'scripted_solubility_witnesses':scripted_witnesses,
            'cause_counts':dict(Counter(r['cause'] for r in invalid)),
            'limitations':['rejected arguments and final assistant/parent-loop stop reason were not saved',
                           'nonterminal exit cannot be attributed uniquely to model voluntary finish vs parent response/turn budget',
                           'privileged CPU price/SKU witnesses are not model performance or demand-satisfaction scores'],
            'inputs_sha256':{str(p.relative_to(HERE)):sha(p) for p in COHORTS.values()},
            'source_sha256':{str(p.relative_to(REPO)):sha(p) for p in [
                ENV/'web_agent_site/engine/reward.py',ENV/'web_agent_site/engine/variant_price.py',
                REPO/'src/shopping_grpo/training/grpo/dynamic_sampling.py',REPO/'src/shopping_grpo/training/grpo/adapter/runtime.py']},
            'unchanged':'reward values, invalid-group filter, data, evaluation, budget; no task removed'}
        (output/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({'status':result['status'],'replayed':16,'causes':result['cause_counts'],'valid_task_witnesses':len(witnesses),'training':'NOT_RUN'}))
        return result
    finally:server.search_engine.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    audit(p.parse_args().output)

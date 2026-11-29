"""Scheduling audit of saved outputs; never a counterfactual RL performance claim."""
import json
from pathlib import Path
from collections import Counter
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'upstream/src'))
from shopping_grpo.training.grpo.group_quota import missing_proposal_indices


def replay(path,retain):
    events=[json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    pending={'ordinary':0,'recovery':0};steps=0;window=0;generated=0;ledger=[]
    for event in events:
        if event['event']!='generation_batch':continue
        if len(ledger)>=12 or steps>=2:break
        by={r['uid']:r for r in event['rollouts']};kinds={}
        for group in event['groups']:
            kinds[group['uid']]='recovery' if by[group['uid']].get('task_contract') else 'ordinary'
        allowed=set(kinds.values()) if not retain else {k for k in pending if pending[k]<1}
        accepted=[]
        for group in event['groups']:
            kind=kinds[group['uid']]
            if kind not in allowed:continue
            generated+=1
            if group['kept'] and pending[kind]<1:pending[kind]+=1;accepted.append(kind)
        window+=1
        row={'candidate_batch':len(ledger)+1,'generated_families':sorted(allowed),'accepted':accepted,'pending':dict(pending)}
        if pending=={'ordinary':1,'recovery':1}:
            steps+=1;row['scheduled_update']=steps;pending={'ordinary':0,'recovery':0};window=0
        elif window==3:
            row['no_update_window']=True;window=0
            if not retain:pending={'ordinary':0,'recovery':0}
        ledger.append(row)
    return {'status':'RECORDED_STREAM_SCHEDULING_ONLY','retain':retain,'scheduled_updates':steps,
            'candidate_batches':len(ledger),'generated_groups_reused_from_recorded_stream':generated,
            'ledger':ledger,'not_a_new_model_run':True,
            'limitation':'pairing changes alter the first optimizer update and later policy; later saved outputs are not a prediction of a fresh run'}


if __name__=='__main__':
    p=HERE/'checks/staged-gpu-20261128-37499/evidence/training/training_diagnostics.jsonl'
    out=HERE/'checks/waiting-local-20261129';out.mkdir(exist_ok=True)
    value={'original_window':replay(p,False),'same_policy_wait_deficit':replay(p,True)}
    (out/'recorded-stream-replay.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:{'scheduled_updates':v['scheduled_updates'],'candidate_batches':v['candidate_batches'],
                         'reused_groups':v['generated_groups_reused_from_recorded_stream']} for k,v in value.items()},indent=2))

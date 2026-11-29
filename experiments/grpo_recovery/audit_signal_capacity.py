"""Within each recorded policy version: available valid-batch capacity, not new RL updates."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from audit_training_signal import COHORTS,events,HERE
from signal_admission import select_signal_groups
from shopping_grpo.training.grpo.dynamic_sampling import extract_shopping_group_signals,select_reward_varying_groups


def capacity(path):
    versions=defaultdict(lambda:Counter());generated=0;valid=0;all_groups=[]
    for e in events(path):
        if e['event']!='generation_batch':continue
        rows=e['rollouts'];uids=[r['uid'] for r in rows]
        values,success,invalid,reasons=extract_shopping_group_signals(rows)
        _,stats=select_reward_varying_groups(uids,values,terminal_utilities=values,purchase_success=success,
            sampling_invalid=invalid,sampling_invalid_reasons=reasons)
        assert set(stats['kept_uids'])=={g['uid'] for g in e['groups'] if g['kept']}
        by={r['uid']:r for r in rows}
        for g in stats['groups']:
            family='recovery' if by[g['uid']].get('task_contract') else 'ordinary';generated+=1
            all_groups.append((g['uid'],g['kept']))
            if g['kept']:versions[e['global_step']-1][family]+=1;valid+=1
    table=[{'recorded_policy_version':version,'valid_ordinary':v['ordinary'],'valid_recovery':v['recovery'],
            'hard_1plus1_capacity':min(v['ordinary'],v['recovery']),
            'nonblocking_two_group_capacity':sum(v.values())//2} for version,v in sorted(versions.items())]
    return {'generated_groups':generated,'valid_groups':valid,'by_recorded_policy':table,
            'scope':'static capacity per recorded weight version; not a sequence of new optimizer steps',
            'unobserved_proposals':'not invented or backfilled; V8 omitted11 recovery outputs and they remain unknown'}


if __name__=='__main__':
    out=HERE/'checks/signal-audit-local-20261129';out.mkdir(exist_ok=True)
    result={name:capacity(path) for name,path in COHORTS.items()}
    (out/'recorded-policy-capacity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

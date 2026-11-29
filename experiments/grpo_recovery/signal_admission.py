"""CPU-testable candidate: family preference without a hard ordinary-group gate.

Uses the existing valid/nonconstant group filter as input. Never changes reward,
group size, train-batch size, checkpoint requirements or update-count gates.
Not connected to the deployed SDK; no GPU result is claimed.
"""
from collections import Counter


def select_signal_groups(stats,metadata,pending,*,target_groups=2,rollout_n=4,
                         policy_version=0,pending_policy_version=None,pending_uids=()):
    if pending_policy_version is not None and pending_policy_version!=policy_version:
        raise ValueError('old-policy pending group')
    if set(pending)!={'ordinary','recovery'} or any(type(v) is not int or v<0 for v in pending.values()) or sum(pending.values())>target_groups:
        raise ValueError('invalid pending counters')
    if sum(pending.values()) and (pending_policy_version is None or len(set(pending_uids))!=sum(pending.values())):
        raise ValueError('pending groups require their exact policy version and unique uids')
    from shopping_grpo.training.grpo.group_quota import family
    covered=[];candidates=[];uids=set()
    for group in stats['groups']:
        indices=list(group['indices']);covered+=indices
        if group['uid'] in uids or group['uid'] in pending_uids:raise ValueError('duplicate group uid')
        uids.add(group['uid'])
        if len(indices)!=rollout_n or any(type(i) is not int or not 0<=i<len(metadata) for i in indices):
            raise ValueError('partial rollout group')
        rows=[metadata[i] for i in indices];kinds={family(r) for r in rows}
        if len(kinds)!=1 or len({r['task_id'] for r in rows})!=1:raise ValueError('mixed group metadata')
        if group['kept']:
            if group['sampling_invalid'] or not group['reward_varying']:raise ValueError('invalid/constant group cannot fill batch')
            candidates.append((group['uid'],kinds.pop()))
    if sorted(covered)!=list(range(len(metadata))):raise ValueError('group partition differs')
    selected=[];after=Counter(pending)
    while candidates and sum(after.values())<target_groups:
        # Prefer the family with less representation when a choice exists.
        # If only one family is informative, it may fill both existing slots.
        index=min(range(len(candidates)),key=lambda i:(after[candidates[i][1]],i))
        uid,kind=candidates.pop(index);selected.append(uid);after[kind]+=1
    return selected,dict(after),{'status':'CPU_POLICY_CANDIDATE_ONLY','policy_version':policy_version,
        'ordinary_hard_minimum':0,'target_groups':target_groups,'actual_families':dict(after),
        'scope':'same-policy valid varying groups only; no fabricated labels or changed evaluation'}

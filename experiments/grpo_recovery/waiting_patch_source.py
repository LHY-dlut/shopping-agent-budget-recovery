"""Exact optional V5 overlay on the previously executed V4, no algorithm math changes."""
import ast,difflib
from pathlib import Path
from quota_patch_source import build_sources as v4_sources,apply_unified,digest,REPO


def build_sources():
    original,parent,source=v4_sources()
    def once(old,new):
        nonlocal source
        if source.count(old)!=1:raise ValueError('V4 SDK anchor differs: '+old[:75])
        source=source.replace(old,new)
    once('SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V4','SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V5')
    once('quota_settings, select_quota_groups\n','quota_settings, select_quota_groups, missing_proposal_indices\n')
    once('        quota_total_generation_batches = 0\n','        quota_total_generation_batches = 0\n        quota_pending_policy = None\n')
    anchor='                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature\n'
    once(anchor,anchor+'''                quota_proposal = None
                if effective_quota and effective_quota.get("deficit_only", False):
                    proposal_indices, quota_proposal = missing_proposal_indices(
                        batch.non_tensor_batch["extra_info"].tolist(), effective_quota["targets"],
                        quota_accepted, self.global_steps, quota_pending_policy)
                    batch = batch.select_idxs(proposal_indices)
''')
    once('                            "effective_quota": quota_diagnostic,\n',
         '                            "effective_quota": quota_diagnostic,\n                            "proposal": quota_proposal,\n')
    once('                            dynamic_accepted_batches.append(accepted_batch)\n',
'''                            if effective_quota and effective_quota.get("retain_pending", False):
                                if quota_pending_policy not in (None, self.global_steps):
                                    raise RuntimeError("cannot retain old-policy rollouts")
                                quota_pending_policy = self.global_steps
                                accepted_batch.meta_info["quota_policy_version"] = self.global_steps
                            dynamic_accepted_batches.append(accepted_batch)
''')
    start=source.index('                                quota_accepted = {"ordinary": 0, "recovery": 0}')
    end=source.index('                                if (\n                                    dynamic_consecutive_skips',start)
    old=source[start:end]
    new='''                                if effective_quota and effective_quota.get("retain_pending", False):
                                    append_training_diagnostic(diagnostics_path, "quota_wait", current_step,
                                        pending=dict(quota_accepted), policy_version=self.global_steps,
                                        pending_policy_version=quota_pending_policy,
                                        total_generation_batches=quota_total_generation_batches)
                                    # This is a no-update window, not an optimizer step.
                                    # Keep at most the target groups while weights are unchanged.
                                    dynamic_num_gen_batches = 0
                                else:
'''+''.join('    '+line if line.strip() else line for line in old.splitlines(keepends=True))
    source=source[:start]+new+source[end:]
    once('                        batch = DataProto.concat(dynamic_accepted_batches)',
'''                        if effective_quota and effective_quota.get("retain_pending", False):
                            if quota_pending_policy != self.global_steps or any(
                                item.meta_info.get("quota_policy_version") != self.global_steps
                                for item in dynamic_accepted_batches):
                                raise RuntimeError("pending rollout weights do not match current policy")
                        batch = DataProto.concat(dynamic_accepted_batches)''')
    once('                        dynamic_consecutive_skips = 0\n                        quota_accepted',
         '                        dynamic_consecutive_skips = 0\n                        quota_pending_policy = None\n                        quota_accepted')
    ast.parse(source)
    return original,parent,source


if __name__=='__main__':
    original,parent,current=build_sources()
    patch=''.join(difflib.unified_diff(original.splitlines(True),current.splitlines(True),
        fromfile='a/verl/trainer/ppo/ray_trainer.py',tofile='b/verl/trainer/ppo/ray_trainer.py',n=0))
    assert apply_unified(original,patch)==current
    (REPO/'patches/verl-0.8.0-shopping-dynamic-sampling.patch').write_text(patch,encoding='utf-8',newline='\n')
    print(digest(current))

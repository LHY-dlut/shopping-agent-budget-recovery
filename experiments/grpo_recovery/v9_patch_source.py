"""Exact optional V6 overlay on V5: nonblocking family preference with same-policy pending."""
import ast
import difflib
from pathlib import Path
from quota_patch_source import apply_unified, digest, REPO
from waiting_patch_source import build_sources as v5_sources


def build_sources():
    original, v4, source = v5_sources()
    parent = source

    def once(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError('V5 SDK anchor differs: ' + old[:80])
        source = source.replace(old, new)

    once('SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V5', 'SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V6')
    once(
        'from shopping_grpo.training.grpo.group_quota import quota_settings, select_quota_groups, missing_proposal_indices\n',
        'from shopping_grpo.training.grpo.group_quota import quota_settings, select_quota_groups, select_nonblocking_quota_groups, missing_proposal_indices\n',
    )
    once(
        '        quota_total_generation_batches = 0\n'
        '        quota_pending_policy = None\n',
        '        quota_total_generation_batches = 0\n'
        '        quota_pending_policy = None\n'
        '        quota_pending_uids = []\n',
    )
    once(
        '                        if effective_quota:\n'
        '                            accepted_uids, quota_accepted, quota_diagnostic = select_quota_groups(\n'
        '                                group_stats, batch.non_tensor_batch["extra_info"].tolist(),\n'
        '                                effective_quota["targets"], quota_accepted, dynamic_rollout_n)\n',
        '                        if effective_quota:\n'
        '                            if effective_quota.get("allow_flexible_fill", False):\n'
        '                                accepted_uids, quota_accepted, quota_diagnostic = select_nonblocking_quota_groups(\n'
        '                                    group_stats, batch.non_tensor_batch["extra_info"].tolist(),\n'
        '                                    effective_quota["targets"], quota_accepted, dynamic_rollout_n,\n'
        '                                    policy_version=self.global_steps,\n'
        '                                    pending_policy_version=quota_pending_policy,\n'
        '                                    pending_uids=quota_pending_uids)\n'
        '                            else:\n'
        '                                accepted_uids, quota_accepted, quota_diagnostic = select_quota_groups(\n'
        '                                    group_stats, batch.non_tensor_batch["extra_info"].tolist(),\n'
        '                                    effective_quota["targets"], quota_accepted, dynamic_rollout_n)\n',
    )
    once(
        '                                quota_pending_policy = self.global_steps\n'
        '                                accepted_batch.meta_info["quota_policy_version"] = self.global_steps\n',
        '                                quota_pending_policy = self.global_steps\n'
        '                                quota_pending_uids.extend(accepted_uids)\n'
        '                                accepted_batch.meta_info["quota_policy_version"] = self.global_steps\n',
    )
    once(
        '                                else:\n'
        '                                    quota_accepted = {"ordinary": 0, "recovery": 0}\n',
        '                                else:\n'
        '                                    quota_pending_policy = None\n'
        '                                    quota_pending_uids = []\n'
        '                                    quota_accepted = {"ordinary": 0, "recovery": 0}\n',
    )
    once(
        '                        if effective_quota:\n'
        '                            if quota_accepted != effective_quota["targets"]:\n'
        '                                raise RuntimeError("effective group quota not met before update")\n'
        '                            metrics.update({"quota/trained_" + key: value for key, value in quota_accepted.items()})\n',
        '                        if effective_quota:\n'
        '                            if effective_quota.get("allow_flexible_fill", False):\n'
        '                                if sum(quota_accepted.values()) != dynamic_target_prompts:\n'
        '                                    raise RuntimeError("nonblocking group quota total not met before update")\n'
        '                            elif quota_accepted != effective_quota["targets"]:\n'
        '                                raise RuntimeError("effective group quota not met before update")\n'
        '                            metrics.update({"quota/trained_" + key: value for key, value in quota_accepted.items()})\n',
    )
    once(
        '                        quota_pending_policy = None\n'
        '                        quota_accepted = {"ordinary": 0, "recovery": 0}\n',
        '                        quota_pending_policy = None\n'
        '                        quota_pending_uids = []\n'
        '                        quota_accepted = {"ordinary": 0, "recovery": 0}\n',
    )
    ast.parse(source)
    return original, parent, source


def write_patch():
    original, parent, current = build_sources()
    patch = ''.join(
        difflib.unified_diff(
            original.splitlines(True),
            current.splitlines(True),
            fromfile='a/verl/trainer/ppo/ray_trainer.py',
            tofile='b/verl/trainer/ppo/ray_trainer.py',
            n=0,
        )
    )
    if apply_unified(original, patch) != current:
        raise ValueError('generated V6 patch is not exact')
    destination = REPO / 'patches/verl-0.8.0-shopping-dynamic-sampling.patch'
    destination.write_text(patch, encoding='utf-8', newline='\n')
    return digest(parent), digest(current), digest(patch)


if __name__ == '__main__':
    parent_sha, current_sha, patch_sha = write_patch()
    print(f'parent_sha256={parent_sha}')
    print(f'patched_sha256={current_sha}')
    print(f'patch_file_sha256={patch_sha}')

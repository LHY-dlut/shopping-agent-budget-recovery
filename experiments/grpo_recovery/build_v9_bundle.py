"""V9 immutable bundle overlay on V8: nonblocking admission, native policy failure 0.0, lr=1e-5, 40 steps, concurrency=4."""
import gzip
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from full_checkpoint import read, save, sha
from launch import verify_payload
from v9_patch_source import build_sources, digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] / 'upstream'
NAME = 'grpo-recovery-v9'
CHANGED = {
    'src/shopping_grpo/training/grpo/group_quota.py',
    'src/shopping_grpo/training/grpo/adapter/runtime.py',
    'src/shopping_grpo/training/grpo/adapter/agent_loop.py',
    'src/shopping_grpo/training/grpo/adapter/tools.py',
    'scripts/apply_verl_dynamic_sampling_patch.py',
    'scripts/check_grpo_runtime.py',
    'patches/verl-0.8.0-shopping-dynamic-sampling.patch',
}

V9_PILOT_YAML = """# V9 pilot: nonblocking family-preference admission + native nonterminal policy failure as 0.0
# + LoRA GRPO lr=1e-5, 40 updates, rollout concurrency 4.
defaults:
  - grpo_recovery_pilot
  - _self_

actor_rollout_ref:
  actor:
    use_kl_loss: true
    kl_loss_coef: 0.01
    optim:
      lr: 1.0e-5
      lr_warmup_steps_ratio: 0.05
  rollout:
    n: 4
    temperature: 1.0
    max_num_seqs: 4
    agent:
      num_workers: 4

shopping_dynamic_sampling:
  enable: true
  max_num_gen_batches: 3
  max_consecutive_skipped_updates: 10
  effective_quota:
    enable: true
    retain_same_policy_pending: true
    deficit_only_generation: false
    allow_flexible_fill: true
    ordinary: 1
    recovery: 1
    max_total_generation_batches: 200

ray_kwargs:
  ray_init:
    runtime_env:
      env_vars:
        SHOPPING_NATIVE_POLICY_FAILURE_AS_ZERO: "true"

trainer:
  resume_mode: disable
  total_epochs: 1
  total_training_steps: 40
  save_freq: 40
  max_actor_ckpt_to_keep: 1
  test_freq: -1
  val_before_train: false
"""

V9_SMOKE_YAML = """# Separate fresh 2-update V9 smoke; never continued/combined into the 40-update pilot.
defaults:
  - v9_pilot
  - _self_

actor_rollout_ref:
  actor:
    optim:
      lr_warmup_steps_ratio: 0.0

shopping_dynamic_sampling:
  effective_quota:
    max_total_generation_batches: 12

trainer:
  total_training_steps: 2
  save_freq: 2
"""


def build(output=None):
    parent = HERE / 'ready-wait-v8'
    old = read(parent / 'plan.json')
    verify_payload(parent, old)
    output = Path(output) if output is not None else (HERE / 'ready-v9')
    if output.exists():
        raise ValueError('preserve previous bundle; choose a new version')

    original, _, v6_source = build_sources()
    del original
    v6_sha = digest(v6_source)

    with tempfile.TemporaryDirectory(dir=HERE, prefix='v9-bundle-') as temp:
        root = Path(temp) / NAME
        root.mkdir()
        for name in old['files']:
            dst = root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / name, dst)

        plan = {k: v for k, v in old.items() if k not in {'files', 'updates'}}
        plan.update(
            schema='approved-grpo-nonblocking-v9',
            status='LOCAL_PREPARED_NOT_DEPLOYED',
            parent_plan_sha256=sha(parent / 'plan.json'),
            parent_archive_sha256=sha(parent / 'grpo-recovery-quota-wait-v8.tar.gz'),
            deployment_revision='nonblocking-policy-failure-zero-lr1e5-40steps-v9',
            reason=(
                'V9 route-B bundle: nonblocking family preference (SDK V6), '
                'native nonterminal policy failures as 0.0 (price-unverifiable still dropped), '
                'LoRA lr=1e-5, 40 pilot updates, rollout concurrency 4; frozen ChatV5 evaluation unchanged'
            ),
            updates={},
        )
        for name, spec in old['updates'].items():
            if name in CHANGED:
                shutil.copyfile(REPO / name, root / 'patches' / name)
            elif sha(REPO / name) != spec['after']:
                raise ValueError('unrelated source changed: ' + name)
            plan['updates'][name] = {'before': spec['after'], 'after': sha(root / 'patches' / name)}

        (root / 'configs/v9_pilot.yaml').write_text(V9_PILOT_YAML, encoding='utf-8', newline='\n')
        (root / 'configs/v9_smoke.yaml').write_text(V9_SMOKE_YAML, encoding='utf-8', newline='\n')
        shutil.copyfile(HERE / 'v9_ablation.py', root / 'v9_ablation.py')
        shutil.copyfile(HERE / 'prepare_v9.py', root / 'prepare_v9.py')
        shutil.copyfile(HERE / 'V9_DELIVERY.md', root / 'README.md')

        protocol_path = root / 'eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'
        if sha(protocol_path) != old['evaluation_protocol_sha256']:
            raise ValueError('frozen ChatV5 evaluation protocol hash mismatch')

        plan['pilot'] = dict(
            old['pilot'],
            required_optimizer_updates=40,
            checkpoint_every_updates=40,
            keep_owned_checkpoints=1,
            config_file='configs/v9_pilot.yaml',
            smoke_config_file='configs/v9_smoke.yaml',
            learning_rate=1.0e-5,
            lr_warmup_steps_ratio=0.05,
            kl_loss_coef=0.01,
            rollout_max_num_seqs=4,
            agent_num_workers=4,
        )
        plan['sampling_ablation'] = dict(
            old['sampling_ablation'],
            name='nonblocking-policy-failure-zero-v9',
            proposal='one native + one recovery per generation batch (deficit_only_generation=false)',
            effective={'ordinary_preference': 1, 'recovery_preference': 1, 'ordinary_hard_minimum': 0, 'target_total': 2},
            allow_flexible_fill=True,
            retain_same_policy_pending=True,
            deficit_only_generation=False,
            native_policy_failure_as_zero=True,
            native_policy_failure_reasons=[
                'max_steps',
                'too_many_guard_rejections',
                'assistant_finished_without_environment_done',
            ],
            price_unverifiable_policy='still_sampling_invalid_whole_group_dropped',
            reward_filter='finite-valid and reward-varying groups; native nonterminal policy failure=0.0; unverifiable prices still dropped',
            max_total_generation_batches={'smoke': 12, 'pilot': 200},
            quota_unmet='keep bounded same-policy pending with UID dedup; prefer family balance, allow 0+2 / 2+0 fill',
            policy_version_guard=True,
            budget_changed=True,
            hyperparameters_changed={'lr': '1e-6->1e-5', 'total_training_steps': '20->40', 'rollout_concurrency': '2->4'},
        )

        lock = read(root / 'ablation-lock.json')
        lock.update(
            sampling=plan['sampling_ablation'],
            pilot=plan['pilot'],
            sdk_patched_sha256=v6_sha,
            sdk_patch_marker='SHOPPING_GRPO_DYNAMIC_SAMPLING_PATCH_V6',
        )
        for rel, expected_sha in lock['reward_sources_sha256'].items():
            if sha(HERE.parents[1] / rel) != expected_sha:
                raise ValueError('frozen native ShopSimulator reward source changed: ' + rel)
        save(root / 'ablation-lock.json', lock)

        plan['files'] = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
        save(root / 'plan.json', plan)
        verify_payload(root, plan)

        files = {p.relative_to(root).as_posix(): p for p in root.rglob('*') if p.is_file()}
        archive = root / (NAME + '.tar.gz')
        with archive.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tar:
                for name, p in sorted(files.items()):
                    entry = tarfile.TarInfo(NAME + '/' + name)
                    entry.mode = 0o644
                    entry.size = p.stat().st_size
                    with p.open('rb') as f:
                        tar.addfile(entry, f)
        with tarfile.open(archive) as tar:
            assert set(tar.getnames()) == {NAME + '/' + n for n in files}
            for name, p in files.items():
                assert hashlib.file_digest(tar.extractfile(NAME + '/' + name), 'sha256').hexdigest() == sha(p)
        result = {
            'status': 'LOCAL_VERIFIED_NOT_DEPLOYED',
            'bundle': str(output),
            'members': len(files),
            'bytes': archive.stat().st_size,
            'archive_sha256': sha(archive),
            'plan_sha256': sha(root / 'plan.json'),
            'sdk_patched_sha256': v6_sha,
            'evaluation_protocol_sha256': old['evaluation_protocol_sha256'],
            'gpu_training': 'NOT_RUN',
        }
        save(root / 'bundle-check.json', result)
        root.rename(output)
    return result


if __name__ == '__main__':
    print(json.dumps(build(), indent=2))

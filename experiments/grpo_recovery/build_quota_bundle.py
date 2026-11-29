"""Freeze a small parent-verified quota package; no SSH, weights or installs."""
import argparse
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile

from launch import read, save, sha, verify_payload
from eval_protocol import load
from quota_patch_source import build_sources, digest

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
NAME = 'grpo-recovery-quota-v7'
CHANGED = ('scripts/apply_verl_dynamic_sampling_patch.py', 'scripts/check_grpo_config.py',
           'scripts/check_grpo_runtime.py', 'patches/verl-0.8.0-shopping-dynamic-sampling.patch')
NEW = ('src/shopping_grpo/training/grpo/group_quota.py',)
HELPERS = ('launch.py', 'quota_ablation.py', 'run_pilot_session.py', 'grpo_smoke_probe.py',
           'finish_pilot_session.py', 'quota_postprocess.py', 'collect_quota_results.py',
           'gpu_session_guard.py', 'quota_session_guard.py', 'check_clone_readiness.py')


def build(destination, parent=HERE/'ready-metadata-v6'):
    destination = Path(destination).resolve()
    if not destination.is_relative_to(WORKSPACE) or destination.exists():
        raise ValueError('use a new bundle directory inside this workspace; preserve prior bundles')
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = Path(parent).resolve()
    old = read(parent/'plan.json'); verify_payload(parent, old)
    protocol_path = HERE/'eval-v5/eval_workspace/experiments/grpo_recovery/evaluation/protocol.json'
    protocol = load(protocol_path, WORKSPACE)
    _, _, patched = build_sources()
    for name, spec in old['updates'].items():
        if name not in CHANGED and sha(WORKSPACE/'upstream'/name) != spec['after']:
            raise ValueError('unrelated native source changed; review before packaging: '+name)
    with tempfile.TemporaryDirectory(prefix='quota-stage-', dir=destination.parent) as temp:
        dest = Path(temp)/NAME; dest.mkdir()
        for name in old['files']:
            if name.startswith('eval_workspace/'):
                continue
            target = dest/name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent/name, target)
        plan = {k: deepcopy(v) for k,v in old.items() if k not in {'files', 'updates'}}
        plan.update(schema='approved-grpo-effective-quota-v7', status='LOCAL_PREPARED_NOT_DEPLOYED',
            deployment_revision='balanced-proposals-and-effective-1plus1-quota-v7',
            parent_plan_sha256=sha(parent/'plan.json'), parent_archive_sha256=sha(parent/'grpo-recovery-metadata-v6.tar.gz'),
            updates={}, gpu_pilot='NOT_RUN', model_evaluation='NOT_RUN',
            evaluation_protocol_sha256=sha(protocol_path), evaluation_protocol_ids={k:v['protocol_id'] for k,v in protocol['panels'].items()},
            sampling_ablation={'name': 'effective-recovery-quota-v1', 'proposal': 'one native + one recovery per generation batch',
                'effective': {'ordinary': 1, 'recovery': 1}, 'rollout_n': 4,
                'reward_filter': 'unchanged finite-valid and reward-varying groups',
                'max_generation_batches_per_window': 3, 'max_consecutive_skipped_updates': 10,
                'max_total_generation_batches': {'smoke': 12, 'pilot': 120},
                'quota_unmet': 'discard pending window, skip; no borrowing, no stale cross-update replay',
                'ordinary_unique_pool': 997, 'recovery_unique_pool': 132, 'pool_bytes_changed': False,
                'scope': 'proposal + acceptance sampling policy, not separate causal effects',
                'full_state_resume': 'NOT_RUN_DISABLED', 'automatic_training': False})
        plan['pilot']['config_file'] = 'configs/quota20.yaml'
        for name, spec in old['updates'].items():
            source = WORKSPACE/'upstream'/name
            target = dest/'patches'/name
            shutil.copyfile(source, target)
            plan['updates'][name] = {'before': spec['after'], 'after': sha(target)}
        for name in NEW:
            target = dest/'patches'/name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WORKSPACE/'upstream'/name, target)
            plan['updates'][name] = {'before': None, 'after': sha(target)}
        for name in HELPERS: shutil.copyfile(HERE/name, dest/name)
        shutil.copyfile(HERE/'QUOTA_NEXT_RUN.md', dest/'README.md')
        # Inherit the exact prior recipe and keep candidate YAML outside native configs.
        (dest/'configs').mkdir()
        for source in (parent/'patches/configs').glob('grpo*.yaml'):
            shutil.copyfile(source, dest/'configs'/source.name)
        for name in ('quota20.yaml', 'quota_smoke.yaml'): shutil.copyfile(HERE/name, dest/'configs'/name)
        for source in (HERE/'eval-v5/eval_workspace').rglob('*'):
            if source.is_file() and '__pycache__' not in source.parts:
                target = dest/'eval_workspace'/source.relative_to(HERE/'eval-v5/eval_workspace')
                target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source,target)
        # Frozen observed SFT control: reuse these rows, never rerun/pick failures.
        baseline = HERE/'checks/gpu3h-20261128-28260/evidence/session/evaluation-chat-v5'
        baseline_files = {}
        for panel in protocol['panels']:
            for source in sorted((baseline/panel/'sft').glob('*')):
                if source.is_file():
                    relative = source.relative_to(baseline)
                    target = dest/'baseline'/relative; target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source,target); baseline_files[relative.as_posix()] = sha(target)
        if len(baseline_files) != 192: raise ValueError('missing immutable SFT rows/traces')
        save(dest/'baseline-manifest.json', {'schema': 'reused-observed-sft-control-v1', 'files': baseline_files,
            'model_sha256': plan['model']['weight_sha256'], 'protocol_ids': plan['evaluation_protocol_ids'],
            'scope': 'previous observed development results; not new held-out evaluation'})
        save(dest/'ablation-lock.json', {'sampling': plan['sampling_ablation'], 'model': plan['model'],
            'train_manifest_sha256': sha(dest/'data/manifest.json'), 'train_sha256': sha(dest/'data/train.parquet'),
            'registry_sha256': sha(dest/'data/task-registry.json'), 'evaluation_protocol_sha256': sha(protocol_path),
            'sdk_patched_sha256': digest(patched), 'protected_config': plan['protected_config'],
            'learning_config_sha256': {n: sha(dest/'patches'/n) for n in old['updates'] if n.startswith('configs/')},
            'reward_sources_sha256': {n: sha(WORKSPACE/n) for n in protocol['common']['source_files'] if 'reward' in n}})
        plan['files'] = {p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
        save(dest/'plan.json', plan); verify_payload(dest,plan)
        files = {p.relative_to(dest).as_posix():p for p in dest.rglob('*') if p.is_file()}
        archive = dest/(NAME+'.tar.gz')
        with archive.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tar:
                for name,file in sorted(files.items()):
                    entry=tarfile.TarInfo(NAME+'/'+name); entry.mode=0o644; entry.size=file.stat().st_size
                    with file.open('rb') as stream: tar.addfile(entry,stream)
        with tarfile.open(archive) as tar:
            if set(tar.getnames()) != {NAME+'/'+n for n in files}: raise ValueError('archive members differ')
            for name,file in files.items():
                if hashlib.file_digest(tar.extractfile(NAME+'/'+name),'sha256').hexdigest()!=sha(file):
                    raise ValueError('archive member hash differs: '+name)
        archive.with_suffix(archive.suffix+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n',encoding='utf-8')
        result={'status':'LOCAL_BUNDLE_VERIFIED_NOT_DEPLOYED','members':len(files),'bytes':archive.stat().st_size,
                'archive_sha256':sha(archive),'plan_sha256':sha(dest/'plan.json'),
                'server_dependency_files':'EXCLUDED','weights':'EXCLUDED','gpu_training':'NOT_RUN',
                'evaluation_protocol_ids':plan['evaluation_protocol_ids']}
        save(dest/'bundle-check.json',result); dest.rename(destination)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'ready-quota-v7-final')
    print(json.dumps(build(parser.parse_args().output),indent=2))

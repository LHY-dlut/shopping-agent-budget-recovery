"""Build a parent-fingerprinted v3 repair/evaluation/pilot bundle without ML dependencies."""
import argparse
import gzip
import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from launch import read, save, sha, verify_payload
from eval_protocol import HERE, WORKSPACE, SOURCE_DATA, SUPPORT_DIRS, load

NAME = 'grpo-recovery-pilot-v3'
EVALUATION_CODE = ('eval_protocol.py', 'evaluate_pilot.py', 'eval_aggregate.py', 'model_receipts.py', 'hf_eval_service.py')


def build(destination, parent=HERE / 'ready-http-v2'):
    destination, parent = Path(destination).resolve(), Path(parent).resolve()
    if destination.exists():
        raise FileExistsError('preserve existing deployment bundle; use a new output directory')
    previous = read(parent / 'plan.json')
    verify_payload(parent, previous)
    protocol = load(HERE / 'evaluation/protocol.json', WORKSPACE)
    repo = WORKSPACE / 'upstream'
    with tempfile.TemporaryDirectory(prefix='pilot-bundle-', dir=destination.parent) as scratch:
        dest = Path(scratch) / NAME
        dest.mkdir()
        for name in previous['files']:
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent / name, target)
        plan = {k: v for k, v in previous.items() if k not in {'files', 'updates'}}
        plan.update(schema='approved-grpo-pilot-deployment-v3', status='LOCAL_PREPARED_NOT_DEPLOYED',
                    deployment_revision='ray-export-evaluation-pilot-v3',
                    parent_plan_sha256=sha(parent / 'plan.json'),
                    parent_archive_sha256=read(parent / 'bundle-check.json')['archive_sha256'],
                    updates={}, pilot={'required_optimizer_updates': 20, 'train_rows': 1129, 'rollouts_per_prompt': 4,
                                      'temperature': 1.0, 'checkpoint_every_updates': 5, 'keep_owned_checkpoints': 1,
                                      'minimum_free_disk_bytes': 20 * 1024**3, 'auto_start': False},
                    evaluation_protocol_sha256=sha(HERE / 'evaluation/protocol.json'),
                    adapter_backup={'status': 'PENDING_NO_CARD', 'training_scope': 'historical two-update smoke only'},
                    gpu_pilot='NOT_RUN', evaluation='NOT_RUN')
        updates = list(previous['updates']) + ['scripts/export_grpo.py', 'configs/grpo_recovery_pilot.yaml']
        for name in updates:
            source, target = repo / name, dest / 'patches' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name in previous['updates']:
                before = previous['updates'][name]['after']
            else:
                result = subprocess.run(['git', '-C', str(repo), 'show', 'HEAD:' + name], capture_output=True)
                before = hashlib.sha256(result.stdout).hexdigest() if result.returncode == 0 else None
            shutil.copyfile(source, target)
            plan['updates'][name] = {'before': before, 'after': sha(target)}
        for name in ('launch.py', 'backup_adapter.py'):
            shutil.copyfile(HERE / name, dest / name)
        shutil.copyfile(HERE / 'NEXT_RUN.md', dest / 'README.md')
        # This small side workspace reuses the existing simulator and frozen
        # graders. No weights, environments, catalog, dependency locks or journals.
        workspace = dest / 'eval_workspace'
        files = set(SOURCE_DATA) - {n for n in SOURCE_DATA if n.startswith('upstream/')}
        for name in SUPPORT_DIRS:
            files.update(p.relative_to(WORKSPACE).as_posix() for p in (WORKSPACE / 'experiments' / name).glob('*.py'))
        files.update('experiments/grpo_recovery/' + n for n in EVALUATION_CODE)
        files.add('experiments/grpo_recovery/evaluation/protocol.json')
        for name in files:
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(WORKSPACE / name, target)
        plan['files'] = {p.relative_to(dest).as_posix(): sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
        save(dest / 'plan.json', plan)
        verify_payload(dest, plan)
        files = {p.relative_to(dest).as_posix(): p for p in dest.rglob('*') if p.is_file()}
        archive = dest / (NAME + '.tar.gz')
        with archive.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', filename='', mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w') as tar:
                for name, file in sorted(files.items()):
                    entry = tarfile.TarInfo(NAME + '/' + name)
                    entry.mode, entry.size = 0o644, file.stat().st_size
                    with file.open('rb') as stream:
                        tar.addfile(entry, stream)
        with tarfile.open(archive) as tar:
            if set(tar.getnames()) != {NAME + '/' + n for n in files}:
                raise ValueError('archive member set differs')
            for name, file in files.items():
                if hashlib.file_digest(tar.extractfile(NAME + '/' + name), 'sha256').hexdigest() != sha(file):
                    raise ValueError('archive member hash differs: ' + name)
        archive.with_suffix(archive.suffix + '.sha256').write_text(sha(archive) + '  ' + archive.name + '\n', encoding='utf-8')
        save(dest / 'bundle-check.json', {'status': 'LOCAL_BUNDLE_VERIFIED', 'members': len(files), 'bytes': archive.stat().st_size,
                                         'archive_sha256': sha(archive), 'parent_plan_sha256': sha(parent / 'plan.json'),
                                         'dependency_files': 'EXCLUDED', 'model_weights': 'EXCLUDED',
                                         'remote_deployment': 'NOT_RUN', 'pilot_training': 'NOT_RUN', 'model_evaluation': 'NOT_RUN'})
        dest.rename(destination)
    return read(destination / 'bundle-check.json')


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'ready-pilot-v3')
    print(json.dumps(build(parser.parse_args().output), indent=2))

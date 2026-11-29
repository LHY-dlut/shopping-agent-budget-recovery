"""Reject incomplete clones/insufficient disk before starting a paid GPU workload.

Stdlib only. Readiness means that this experiment's required file set and disk
conditions are verified. It does not certify the platform's entire background
copy job. Platform confirmation is evidence, not a manual approval requirement.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

MINIMUM_FREE = 20 * 1024**3


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(project, bundle, *, copy_confirmed=False, disk_usage=shutil.disk_usage, quiet_seconds=30, pause=time.sleep):
    project, bundle = Path(project).resolve(), Path(bundle).resolve()
    issues, checked = [], 0
    output = {'status': 'BLOCKED', 'project': str(project), 'bundle': str(bundle),
              'copy_completion_confirmed': copy_confirmed, 'minimum_free_bytes': MINIMUM_FREE,
              'readiness_scope': 'required_experiment_files_and_disk_only',
              'model_loaded': 'NOT_RUN', 'gpu': 'NOT_RUN', 'issues': issues}
    if not project.is_dir() or not (bundle / 'plan.json').is_file():
        issues.append('project or reviewed deployment plan missing')
        return output
    plan = json.loads((bundle / 'plan.json').read_text(encoding='utf-8'))
    free_before = disk_usage(project).free
    output['free_before'] = free_before
    if free_before < MINIMUM_FREE:
        issues.append('less than 20 GiB free; cannot safely save the new pilot checkpoint/export')
    def verify(path, expected, label):
        nonlocal checked
        path = Path(path)
        if not path.is_file():
            issues.append('missing ' + label)
        elif sha(path) != expected:
            issues.append('checksum differs: ' + label)
        else:
            checked += 1
    for name, expected in plan['protected_config'].items():
        verify(project / name, expected, 'protected ' + name)
    for name, spec in plan['updates'].items():
        verify(project / name, spec['after'], 'deployed source ' + name)
    # A stale CPU_READY from the source instance must not certify an empty src/
    # on the new clone. Check every frozen upstream/evaluation file explicitly.
    workspace = bundle / 'eval_workspace'
    protocol_path = workspace / 'experiments/grpo_recovery/evaluation/protocol.json'
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        for name, expected in protocol['common']['source_files'].items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts:
                issues.append('unsafe frozen source path: ' + name)
                continue
            target = project / name[len('upstream/'):] if name.startswith('upstream/') else workspace / name
            verify(target, expected, 'frozen ' + name)
    else:
        issues.append('frozen evaluation protocol missing')
    for name, expected in plan['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            issues.append('unsafe payload path: ' + name)
        else:
            verify(bundle / relative, expected, 'payload ' + name)
    model = plan['model']
    if not re.fullmatch('[0-9a-f]{40}', str(model.get('base_revision', ''))):
        issues.append('model revision unresolved')
    if issues:
        output['full_model_hash'] = 'NOT_RUN_PREREQUISITES_BLOCKED'
    else:
        verify(Path(model['model_path']) / 'model.safetensors', model['weight_sha256'], 'frozen SFT weight')
        output['full_model_hash'] = 'VERIFIED' if not issues else 'FAILED'
    if quiet_seconds:
        pause(quiet_seconds)
    free_after = disk_usage(project).free
    output.update(free_after=free_after, verified_files=checked, quiet_seconds=quiet_seconds)
    if abs(free_after - free_before) > 1024**2:
        issues.append('filesystem still changing (>1 MiB); finish clone/copy before GPU work')
    if free_after < MINIMUM_FREE and not any('20 GiB' in x for x in issues):
        issues.append('less than 20 GiB free after verification')
    if not issues:
        output['status'] = 'FILES_AND_SPACE_READY_RUNTIME_NOT_RUN'
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--copy-complete-confirmed', action='store_true')
    args = p.parse_args()
    result = check(args.project, args.bundle, copy_confirmed=args.copy_complete_confirmed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if not result['issues'] else 2)


if __name__ == '__main__':
    main()
